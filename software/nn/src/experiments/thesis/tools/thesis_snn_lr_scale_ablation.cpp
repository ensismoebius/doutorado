/**
 * @file src/experiments/thesis/tools/thesis_snn_lr_scale_ablation.cpp
 * @brief Controlled ablation of TrainerConfig::snn_lr_scale on the thesis DSNN.
 *
 * Sweeps snn_lr_scale in {0.0, 0.01, 0.1, 1.0, 10.0} on the exact Phase 01 DSNN
 * profiles for Coretto voice and pronounced EEG, keeping folds, initial weights,
 * standardization, and mini-batches identical across scales within each (modality,
 * repeat, fold). Writes results.csv, read by thesis_build_text_numbers.py (keys lrs.*)
 * for the thesis section sec:resAblacaoLrBiofisico (chapter 4).
 */

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "Backend.hpp"
#include "IndexIntersection.hpp"
#include "ThesisConfig.hpp"
#include "ThesisDataset.hpp"
#include "ThesisFeatureExtraction.hpp"
#include "ThesisParameters.hpp"
#include "core/training/Trainer.hpp"
#include "core/training/TrainerConfig.hpp"
#include "experiments/thesis/lib/src/ThesisDsnnClassifier.hpp"
#include "layers/losses/CrossEntropyLoss.hpp"
#include "statistics/GenuineImpostorEERScorer.hpp"
#include "statistics/GroupKFoldPolicy.hpp"
#include "tensor/Tensor.hpp"
#include "utility/ModelEvalScope.hpp"
#include "utility/SeedMix.hpp"

namespace
{

struct Scaler
{
    std::vector<double> mean;
    std::vector<double> inv_std;
};

Scaler fit_scaler(const nn::Tensor& X, const std::vector<size_t>& idx)
{
    const auto D = static_cast<size_t>(X.cols());
    Scaler s{std::vector<double>(D, 0.0), std::vector<double>(D, 0.0)};
    for (size_t i : idx)
        for (size_t j = 0; j < D; ++j)
            s.mean[j] += X.at(static_cast<nn::Index>(i), static_cast<nn::Index>(j));
    const double n = static_cast<double>(idx.size());
    for (size_t j = 0; j < D; ++j) s.mean[j] /= n;

    std::vector<double> var(D, 0.0);
    for (size_t i : idx)
        for (size_t j = 0; j < D; ++j)
        {
            const double d = X.at(static_cast<nn::Index>(i), static_cast<nn::Index>(j)) - s.mean[j];
            var[j] += d * d;
        }
    for (size_t j = 0; j < D; ++j)
    {
        const double sd = std::sqrt(var[j] / n);
        s.inv_std[j] = (sd > 1e-8) ? 1.0 / sd : 0.0;
    }
    return s;
}

nn::Tensor apply_scaler(const nn::Tensor& X, const Scaler& s)
{
    nn::Tensor Y = X;
    for (nn::Index i = 0; i < X.rows(); ++i)
        for (nn::Index j = 0; j < X.cols(); ++j)
            Y.at(i, j) = static_cast<float>(
                (static_cast<double>(X.at(i, j)) - s.mean[static_cast<size_t>(j)]) *
                s.inv_std[static_cast<size_t>(j)]);
    return Y;
}

// Use thesis::intersect_indices() directly so train_pairs and test_idx are in ascending
// order, matching run_flat_fold() (IndexIntersection.hpp) and yielding identical mini-batches.

struct LifSnapshot
{
    std::vector<float> R;
    std::vector<float> C;
    std::vector<float> tau;
    std::vector<float> Vth;
};

LifSnapshot capture_lif(const thesis::ThesisDsnnClassifier& model)
{
    LifSnapshot snap;
    const auto sd = model.state_dict();
    // Collect every LIF layer present (lif_in, hidden_lif.0, ...).
    auto collect_prefix = [&](const std::string& p)
    {
        auto itR = sd.find(p + "resistance");
        auto itC = sd.find(p + "capacitance");
        auto itV = sd.find(p + "voltage_threshold");
        if (itR != sd.end() && itC != sd.end() && itV != sd.end())
        {
            const float r = itR->second.at(0, 0);
            const float c = itC->second.at(0, 0);
            const float v = itV->second.at(0, 0);
            snap.R.push_back(r);
            snap.C.push_back(c);
            snap.tau.push_back(r * c);
            snap.Vth.push_back(v);
        }
    };
    collect_prefix("lif_in.");
    for (int i = 0; i < 16; ++i) collect_prefix("hidden_lif." + std::to_string(i) + ".");
    return snap;
}

struct Row
{
    std::string modality;
    float scale = 0.0f;
    int repeat = 0;
    int fold = 0;
    double eer = std::numeric_limits<double>::quiet_NaN();
    double auc = std::numeric_limits<double>::quiet_NaN();
    double final_train_loss = std::numeric_limits<double>::quiet_NaN();
    double mean_firing_rate = std::numeric_limits<double>::quiet_NaN();
    double min_layer_fr = std::numeric_limits<double>::quiet_NaN();
    double max_layer_fr = std::numeric_limits<double>::quiet_NaN();
    double R_min = 0.0, R_max = 0.0;
    double C_min = 0.0, C_max = 0.0;
    double tau_min = 0.0, tau_max = 0.0;
    double Vth_min = 0.0, Vth_max = 0.0;
    double max_abs_delta_tau = 0.0;
    double max_abs_delta_Vth = 0.0;
    int nonfinite = 0;
    int clamped_RC = 0;
    double wall_s = 0.0;
};

struct ProfileSpec
{
    std::string name;
    std::string path;
};

} // namespace

int main(int argc, char** argv)
{
    try
    {
        std::string out_dir = "results/thesis/ablation_snn_lr_scale";
        if (argc > 1) out_dir = argv[1];
        std::filesystem::create_directories(out_dir);

        const std::vector<ProfileSpec> profiles = {
            {"voice", "src/experiments/thesis/profiles/phase01/p01_dsnn_voice_dep_flat_std.json"},
            {"eegpron",
                "src/experiments/thesis/profiles/phase01/p01_dsnn_eegpron_dep_flat_std.json"},
        };
        const std::vector<float> scales = {0.0f, 0.01f, 0.1f, 1.0f, 10.0f};
        const int n_repeats = 3;
        const int k_folds = 5;
        constexpr std::size_t kEnrol =
            static_cast<std::size_t>(thesis::params::kEnrolUtterancesPerSpeaker);
        constexpr float kMinClamp = 1e-4f; // slightly above kMinPositiveParam (1e-5 or 1e-6)

        std::vector<Row> all_rows;

        for (const auto& prof : profiles)
        {
            std::cout << "[Ablation] === Loading " << prof.name << " from " << prof.path
                      << " ===" << "\n"
                      << std::flush;
            auto cfg = thesis::ThesisConfig::from_file(prof.path);
            cfg.validate();

            const auto view = thesis::load_dataset(cfg.dataset);
            const auto feats_vec = thesis::extract_features(view, cfg, nullptr);
            if (feats_vec.empty()) throw std::runtime_error("No features extracted");
            const auto& fv = feats_vec[0].vectors;
            const auto N = static_cast<nn::Index>(fv.size());
            const auto D = static_cast<nn::Index>(fv[0].size());
            const int n_speakers = view.n_subjects;

            std::map<int, int> id_to_class;
            for (const auto& s : view.samples)
                if (!id_to_class.count(s.subject_id))
                    id_to_class[s.subject_id] = static_cast<int>(id_to_class.size());

            std::vector<int> labels;
            std::vector<int> groups;
            labels.reserve(view.samples.size());
            groups.reserve(view.samples.size());
            for (const auto& s : view.samples)
            {
                labels.push_back(id_to_class[s.subject_id]);
                groups.push_back(s.subject_id);
            }

            nn::Tensor all_inputs = nn::Tensor::zeros(N, D);
            nn::Tensor all_targets = nn::Tensor::zeros(N, static_cast<nn::Index>(n_speakers));
            for (nn::Index i = 0; i < N; ++i)
            {
                const auto& row_v = fv[static_cast<size_t>(i)];
                for (nn::Index j = 0; j < D; ++j)
                    all_inputs.at(i, j) = static_cast<float>(row_v[static_cast<size_t>(j)]);
                all_targets.at(i, static_cast<nn::Index>(labels[static_cast<size_t>(i)])) = 1.0f;
            }

            // Prepare all (scale, repeat, fold) jobs so OpenMP can run them cleanly.
            struct Job
            {
                float scale = 0.0F;
                int rep = 0;
                int fold = 0;
                uint32_t seed = 0;
                std::vector<size_t> train_idx;
                std::vector<size_t> test_idx;
            };
            std::vector<Job> jobs;
            for (int rep = 0; rep < n_repeats; ++rep)
            {
                // Matches every thesis run (ThesisClassifiers.cpp:215,
                // ThesisClassifiersInternal.hpp:1014): speaker folds, text split, and model seed
                // use experiment.seed + rep; only sampler_shuffle_seed is tagged with
                // ClassifierShuffle (ThesisClassifiers.cpp:96).
                const uint32_t rep_seed =
                    cfg.experiment.seed + static_cast<uint32_t>(rep); // 42, 43, 44
                const auto tsplit =
                    thesis::make_text_split(view.samples, cfg.classifier.text_mode, rep_seed);
                std::vector<size_t> text_train = tsplit.train_indices;
                std::vector<size_t> text_test = tsplit.test_indices;
                std::sort(text_train.begin(), text_train.end());
                std::sort(text_test.begin(), text_test.end());

                statistics::GroupKFoldPolicy policy(k_folds, true, rep_seed);
                const auto splits = policy.make_splits(view.samples.size(), groups);
                for (int fold = 0; fold < static_cast<int>(splits.size()); ++fold)
                {
                    const auto tr =
                        thesis::intersect_indices(splits[fold].train_indices, text_train);
                    const auto te = thesis::intersect_indices(splits[fold].test_indices, text_test);
                    for (float sc : scales) jobs.push_back({sc, rep, fold, rep_seed, tr, te});
                }
            }

            std::cout << "[Ablation] Running " << jobs.size() << " jobs (N=" << N << ", D=" << D
                      << ", speakers=" << n_speakers << ")..." << "\n"
                      << std::flush;
            std::vector<Row> mod_rows(jobs.size());

            const auto t_start = std::chrono::steady_clock::now();
#pragma omp parallel for schedule(dynamic)
            for (size_t ji = 0; ji < jobs.size(); ++ji)
            {
                const auto& j = jobs[ji];
                const auto jt0 = std::chrono::steady_clock::now();
                Row r;
                r.modality = prof.name;
                r.scale = j.scale;
                r.repeat = j.rep;
                r.fold = j.fold;

                const Scaler scaler = fit_scaler(all_inputs, j.train_idx);
                const nn::Tensor Xn = apply_scaler(all_inputs, scaler);

                std::vector<std::pair<nn::Tensor, nn::Tensor>> train_pairs;
                train_pairs.reserve(j.train_idx.size());
                for (size_t idx : j.train_idx)
                    train_pairs.emplace_back(Xn.row(static_cast<nn::Index>(idx)),
                        all_targets.row(static_cast<nn::Index>(idx)));

                thesis::ThesisDsnnClassifier model(static_cast<int>(D),
                    128,
                    n_speakers,
                    2,
                    j.seed,
                    /*rate_reg=*/std::nullopt,
                    /*tdbn_alpha=*/std::nullopt,
                    thesis::DsnnNeuron{cfg.training.snn_time_steps,
                        cfg.training.membrane_reset,
                        cfg.training.surrogate},
                    /*residual_shortcut=*/true);
                const LifSnapshot before = capture_lif(model);

                nn::training::TrainerConfig tc;
                tc.epochs = cfg.training.epochs;
                tc.learning_rate = cfg.training.learning_rate;
                tc.optimizer_type = cfg.training.optimizer_type;
                tc.grad_clip_norm = cfg.training.gradient_clip_norm;
                tc.batch_size = cfg.training.samples_per_batch;
                tc.weight_decay = cfg.training.weight_decay;
                tc.sampler_shuffle_seed =
                    nn::seed::tagged_seed(nn::seed::Tag::ClassifierShuffle, j.seed);
                tc.snn_lr_scale = j.scale;

                using Loss = CrossEntropyLossImpl<nn::Backend>;
                nn::training::Trainer<thesis::ThesisDsnnClassifier, Loss> trainer(
                    model, tc, Loss{});
                const auto hist = trainer.fit_supervised(train_pairs, {});
                if (!hist.empty()) r.final_train_loss = hist.back().train_loss;

                const LifSnapshot after = capture_lif(model);
                bool any_nan = !std::isfinite(r.final_train_loss);
                bool any_clamped = false;
                r.R_min = r.R_max = after.R[0];
                r.C_min = r.C_max = after.C[0];
                r.tau_min = r.tau_max = after.tau[0];
                r.Vth_min = r.Vth_max = after.Vth[0];
                for (size_t li = 0; li < after.R.size(); ++li)
                {
                    if (!std::isfinite(after.R[li]) || !std::isfinite(after.C[li]) ||
                        !std::isfinite(after.Vth[li]))
                        any_nan = true;
                    if (after.R[li] <= kMinClamp || after.C[li] <= kMinClamp) any_clamped = true;
                    r.R_min = std::min(r.R_min, static_cast<double>(after.R[li]));
                    r.R_max = std::max(r.R_max, static_cast<double>(after.R[li]));
                    r.C_min = std::min(r.C_min, static_cast<double>(after.C[li]));
                    r.C_max = std::max(r.C_max, static_cast<double>(after.C[li]));
                    r.tau_min = std::min(r.tau_min, static_cast<double>(after.tau[li]));
                    r.tau_max = std::max(r.tau_max, static_cast<double>(after.tau[li]));
                    r.Vth_min = std::min(r.Vth_min, static_cast<double>(after.Vth[li]));
                    r.Vth_max = std::max(r.Vth_max, static_cast<double>(after.Vth[li]));
                    r.max_abs_delta_tau = std::max(r.max_abs_delta_tau,
                        std::abs(static_cast<double>(after.tau[li] - before.tau[li])));
                    r.max_abs_delta_Vth = std::max(r.max_abs_delta_Vth,
                        std::abs(static_cast<double>(after.Vth[li] - before.Vth[li])));
                }

                // Evaluate on held-out test speakers.
                const auto Nt = static_cast<nn::Index>(j.test_idx.size());
                nn::Tensor batch = nn::Tensor::zeros(Nt, D);
                std::vector<int> test_labels(j.test_idx.size());
                for (size_t i = 0; i < j.test_idx.size(); ++i)
                {
                    const auto src_i = static_cast<nn::Index>(j.test_idx[i]);
                    test_labels[i] = labels[j.test_idx[i]];
                    for (nn::Index d = 0; d < D; ++d)
                        batch.at(static_cast<nn::Index>(i), d) = Xn.at(src_i, d);
                }

                nn::Tensor logits;
                {
                    ModelEvalScope scope(model);
                    logits = model.forward(batch, false);
                }
                const auto lstats = model.layer_spike_stats();
                double fr_sum = 0.0;
                double fr_min = 1.0, fr_max = 0.0;
                for (const auto& ls : lstats)
                {
                    fr_sum += ls.rate;
                    fr_min = std::min(fr_min, ls.rate);
                    fr_max = std::max(fr_max, ls.rate);
                }
                r.mean_firing_rate =
                    lstats.empty() ? 0.0 : fr_sum / static_cast<double>(lstats.size());
                r.min_layer_fr = fr_min;
                r.max_layer_fr = fr_max;

                std::vector<std::vector<float>> emb(static_cast<size_t>(Nt),
                    std::vector<float>(static_cast<size_t>(n_speakers), 0.0f));
                for (nn::Index i = 0; i < Nt; ++i)
                    for (int c = 0; c < n_speakers; ++c)
                    {
                        const float v = logits.at(i, static_cast<nn::Index>(c));
                        if (!std::isfinite(v)) any_nan = true;
                        emb[static_cast<size_t>(i)][static_cast<size_t>(c)] = v;
                    }

                if (!any_nan)
                {
                    statistics::GenuineImpostorEERScorer scorer(kEnrol);
                    r.eer = scorer.compute_eer(emb, test_labels, n_speakers);
                    r.auc = scorer.compute_auc(emb, test_labels, n_speakers);
                }
                r.nonfinite = any_nan ? 1 : 0;
                r.clamped_RC = any_clamped ? 1 : 0;
                r.wall_s =
                    std::chrono::duration<double>(std::chrono::steady_clock::now() - jt0).count();
                mod_rows[ji] = r;
            }
            const double mod_s =
                std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
            std::cout << "[Ablation] Finished " << prof.name << " in " << std::fixed
                      << std::setprecision(1) << mod_s << " s." << "\n"
                      << std::flush;
            all_rows.insert(all_rows.end(), mod_rows.begin(), mod_rows.end());
        }

        const std::string csv_path = out_dir + "/results.csv";
        std::ofstream out(csv_path);
        out << "modality,scale,repeat,fold,seed_rule,eer,auc,final_train_loss,mean_firing_rate,"
               "min_layer_fr,max_layer_fr,R_min,R_max,C_min,C_max,tau_min,tau_max,"
               "Vth_min,Vth_max,max_abs_delta_tau,max_abs_delta_Vth,nonfinite,clamped_RC,wall_s\n";
        out << std::setprecision(8);
        for (const auto& r : all_rows)
        {
            out << r.modality << "," << r.scale << "," << r.repeat << "," << r.fold << ",mixed-v2,"
                << r.eer << "," << r.auc << "," << r.final_train_loss << "," << r.mean_firing_rate
                << "," << r.min_layer_fr << "," << r.max_layer_fr << "," << r.R_min << ","
                << r.R_max << "," << r.C_min << "," << r.C_max << "," << r.tau_min << ","
                << r.tau_max << "," << r.Vth_min << "," << r.Vth_max << "," << r.max_abs_delta_tau
                << "," << r.max_abs_delta_Vth << "," << r.nonfinite << "," << r.clamped_RC << ","
                << r.wall_s << "\n";
        }
        std::cout << "[Ablation] Wrote " << csv_path << " (" << all_rows.size() << " rows)."
                  << "\n"
                  << std::flush;
        return 0;
    }
    catch (const std::exception& e)
    {
        std::cerr << "[Ablation] ERROR: " << e.what() << "\n" << std::flush;
        return 1;
    }
}
