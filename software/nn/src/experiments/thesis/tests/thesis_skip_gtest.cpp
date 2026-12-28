#include <gtest/gtest.h>
#include <unistd.h>

#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <vector>

#include "../lib/include/ThesisClassifiers.hpp"
#include "../lib/include/ThesisConfig.hpp"
#include "../lib/include/ThesisPerFold.hpp"
#include "../lib/src/ThesisAnnClassifier.hpp"
#include "../lib/src/ThesisDsnnClassifier.hpp"
#include "ThesisTestConfig.hpp"
#include "ValueOf.hpp"
#include "statistics/GenuineImpostorEERScorer.hpp"

namespace
{

auto max_abs_diff(const nn::Tensor& a, const nn::Tensor& b) -> float
{
    EXPECT_EQ(a.rows(), b.rows());
    EXPECT_EQ(a.cols(), b.cols());
    float d = 0.0f;
    for (nn::Index r = 0; r < a.rows(); ++r)
        for (nn::Index c = 0; c < a.cols(); ++c) d = std::max(d, std::abs(a.at(r, c) - b.at(r, c)));
    return d;
}

auto frob_norm(const nn::Tensor& t) -> double
{
    double s = 0.0;
    for (nn::Index r = 0; r < t.rows(); ++r)
        for (nn::Index c = 0; c < t.cols(); ++c) s += double(t.at(r, c)) * double(t.at(r, c));
    return std::sqrt(s);
}

auto make_input(nn::Index B, nn::Index D) -> nn::Tensor
{
    nn::Tensor x(B, D);
    for (nn::Index r = 0; r < B; ++r)
        for (nn::Index c = 0; c < D; ++c)
            x.at(r, c) = 0.5f * std::sin(0.3f * float(r * D + c) + 0.1f);
    return x;
}

TEST(ThesisSkip, DepthZeroIsBitIdenticalWithOrWithoutFlag)
{
    const auto x = make_input(3, 6);
    const auto g_out = nn::Tensor::ones(3, 4).multiply_scalar(0.25f);

    thesis::ThesisAnnClassifier a_skip(6, 8, 4, 1, 42u, "relu", true);
    thesis::ThesisAnnClassifier a_plain(6, 8, 4, 1, 42u, "relu", false);
    EXPECT_EQ(max_abs_diff(a_skip.forward(x, true), a_plain.forward(x, true)), 0.0f);
    EXPECT_EQ(max_abs_diff(a_skip.backward(g_out), a_plain.backward(g_out)), 0.0f);

    thesis::DsnnNeuron n{4, "zero", "exponential"};
    thesis::ThesisDsnnClassifier d_skip(6, 8, 4, 1, 42u, std::nullopt, std::nullopt, n, true);
    thesis::ThesisDsnnClassifier d_plain(6, 8, 4, 1, 42u, std::nullopt, std::nullopt, n, false);
    EXPECT_EQ(max_abs_diff(d_skip.forward(x, true), d_plain.forward(x, true)), 0.0f);
    EXPECT_EQ(max_abs_diff(d_skip.backward(g_out), d_plain.backward(g_out)), 0.0f);
}

TEST(ThesisSkip, InitialWeightsEqualAcrossArmsAtAllDepths)
{
    thesis::DsnnNeuron n{4, "zero", "exponential"};
    for (int B : {1, 2, 4, 8})
    {
        thesis::ThesisAnnClassifier a_skip(6, 8, 4, B + 1, 42u, "relu", true);
        thesis::ThesisAnnClassifier a_plain(6, 8, 4, B + 1, 42u, "relu", false);
        const auto as = a_skip.state_dict();
        const auto ap = a_plain.state_dict();
        for (const auto& [k, v] : as)
            if (k != "residual_shortcut")
            {
                EXPECT_EQ(max_abs_diff(v, ap.at(k)), 0.0f);
            }

        thesis::ThesisDsnnClassifier d_skip(
            6, 8, 4, B + 1, 42u, std::nullopt, std::nullopt, n, true);
        thesis::ThesisDsnnClassifier d_plain(
            6, 8, 4, B + 1, 42u, std::nullopt, std::nullopt, n, false);
        const auto ds = d_skip.state_dict();
        const auto dp = d_plain.state_dict();
        for (const auto& [k, v] : ds)
            if (k != "residual_shortcut")
            {
                EXPECT_EQ(max_abs_diff(v, dp.at(k)), 0.0f);
            }
    }
}

TEST(ThesisSkip, AnnNumericGradientMatchesInBothArms)
{
    const auto x = make_input(2, 5);
    const auto g_out = nn::Tensor::ones(2, 3).multiply_scalar(0.2f);
    constexpr float eps = 1e-3f;
    for (bool shortcut : {true, false})
        for (int B : {1, 2, 4, 8})
        {
            thesis::ThesisAnnClassifier m(5, 6, 3, B + 1, 42u, "relu", shortcut);
            for (auto* p : m.params()) p->zero_grad();
            (void) m.forward(x, true);
            (void) m.backward(g_out);
            auto* w = m.params()[0]; // fc_in.weight
            const float analytical = w->grad().at(0, 0);

            const float orig = w->at(0, 0);
            w->at(0, 0) = orig + eps;
            const auto yp = m.forward(x, false);
            w->at(0, 0) = orig - eps;
            const auto ym = m.forward(x, false);
            w->at(0, 0) = orig;
            float num = 0.0f;
            for (nn::Index r = 0; r < yp.rows(); ++r)
                for (nn::Index c = 0; c < yp.cols(); ++c)
                    num += (yp.at(r, c) - ym.at(r, c)) * g_out.at(r, c);
            num /= (2.0f * eps);
            EXPECT_NEAR(analytical, num, 2e-2f) << "shortcut=" << shortcut << " B=" << B;
        }
}

TEST(ThesisSkip, DsnnFirstLayerGradFiniteAndPrintB8)
{
    const auto x = make_input(4, 6);
    const auto g_out = nn::Tensor::ones(4, 4).multiply_scalar(0.5f);
    thesis::DsnnNeuron n{8, "zero", "exponential"};
    for (bool shortcut : {true, false})
        for (int B : {1, 2, 4, 8})
        {
            thesis::ThesisDsnnClassifier m(
                6, 16, 4, B + 1, 42u, std::nullopt, std::nullopt, n, shortcut);
            for (auto* p : m.params()) p->zero_grad();
            (void) m.forward(x, true);
            (void) m.backward(g_out);
            const double gn = frob_norm(m.params()[0]->grad());
            EXPECT_TRUE(std::isfinite(gn)) << "shortcut=" << shortcut << " B=" << B;
            if (B == 8)
                std::printf(
                    "DSNN B=8 shortcut=%d first_layer_grad_norm=%.6e\n", shortcut ? 1 : 0, gn);
        }
}

TEST(ThesisSkip, SaveLoadRoundTripAndRefusesWrongFlag)
{
    thesis::DsnnNeuron n{4, "zero", "exponential"};
    for (int B : {1, 2, 4, 8})
    {
        thesis::ThesisAnnClassifier a_skip(5, 6, 3, B + 1, 42u, "relu", true);
        thesis::ThesisAnnClassifier a_skip2(5, 6, 3, B + 1, 99u, "relu", true);
        thesis::ThesisAnnClassifier a_plain(5, 6, 3, B + 1, 99u, "relu", false);
        const auto asd = a_skip.state_dict();
        EXPECT_NO_THROW(a_skip2.load_state_dict(asd));
        EXPECT_THROW(a_plain.load_state_dict(asd), std::invalid_argument);

        thesis::ThesisDsnnClassifier d_skip(
            5, 6, 3, B + 1, 42u, std::nullopt, std::nullopt, n, true);
        thesis::ThesisDsnnClassifier d_skip2(
            5, 6, 3, B + 1, 99u, std::nullopt, std::nullopt, n, true);
        thesis::ThesisDsnnClassifier d_plain(
            5, 6, 3, B + 1, 99u, std::nullopt, std::nullopt, n, false);
        const auto dsd = d_skip.state_dict();
        EXPECT_NO_THROW(d_skip2.load_state_dict(dsd));
        EXPECT_THROW(d_plain.load_state_dict(dsd), std::invalid_argument);
    }
}

} // namespace

TEST(ScoreOnlyMode, MatchesRunSplitBitForBitAndRefusesBadInputs)
{
    thesis::ThesisDatasetView view;
    view.n_subjects = 4;
    view.n_stimuli = 2;
    view.samples.resize(16);
    std::vector<std::vector<double>> feats(16, std::vector<double>(6, 0.0));
    for (int s = 0; s < 4; ++s)
        for (int k = 0; k < 4; ++k)
        {
            const std::size_t idx =
                (static_cast<std::size_t>(s) * 4U) + static_cast<std::size_t>(k);
            view.samples[idx].subject_id = s + 1;
            view.samples[idx].stimulus = (k % 2) + 1;
            view.samples[idx].text_phrase = (k % 2 == 0) ? "a" : "e";
            for (std::size_t d = 0; d < 6; ++d)
                feats[idx][d] = static_cast<double>(s * 2 + 1) + 0.1 * static_cast<double>(k + d);
        }
    const std::vector<std::size_t> train_rows = {0, 1, 2, 3, 4, 5, 6, 7};
    const std::vector<std::size_t> test_rows = {8, 9, 10, 11, 12, 13, 14, 15};
    const statistics::GenuineImpostorEERScorer scorer(1);
    const std::string tmp = (std::filesystem::temp_directory_path() /
                             ("thesis_score_only_gtest_" + std::to_string(::getpid())))
                                .string();
    std::filesystem::remove_all(tmp);

    for (const std::string type : {"ann", "dsnn"})
    {
        for (bool shortcut : {true, false})
        {
            thesis::ThesisConfig cfg = thesis::test::phase00("voice");
            cfg.dataset.results_dir = tmp;
            cfg.experiment.run_tag = type + "_" + (shortcut ? "skip" : "plain");
            cfg.paraconsistent = thesis::ThesisConfig::Paraconsistent{};
            cfg.paraconsistent.enabled = false;
            cfg.classifier.enabled = true;
            cfg.classifier.type = type;
            cfg.classifier.text_mode = "dependent";
            cfg.classifier.layer_spec = {
                "linear:8:relu", "residual:2", "linear:N_speakers:identity"};
            cfg.classifier.residual_shortcut = shortcut;
            cfg.training.k_folds = 2;
            cfg.training.nested_cv = false;
            cfg.training.standardize_features = true;
            cfg.training.epochs = 2;
            cfg.training.optimizer_type = "adam";
            cfg.training.learning_rate = 1e-3f;
            cfg.training.gradient_clip_norm = 0.0f;
            cfg.training.samples_per_batch = 4;
            cfg.training.weight_decay = 0.0f;
            if (type == "ann") cfg.training.activation = "relu";
            if (type == "dsnn")
            {
                cfg.training.firing_rate_reg_lambda = 0.0f;
                cfg.training.batch_normalization = "none";
                thesis::test::set_dsnn_neuron(cfg);
            }
            cfg.degradation.enabled = false;
            cfg.selection.enabled = false;
            thesis::test::set_handcrafted(cfg);
            cfg.validate();

            thesis::SplitRun sr;
            sr.fold = 0;
            sr.total_folds = 2;
            sr.save_model = true;
            const auto trained =
                thesis::run_split(view, feats, "hc", cfg, scorer, train_rows, test_rows, sr);
            ASSERT_FALSE(trained.model_path.empty());

            // Score-only on the exact same saved model must be bit-identical.
            const auto scored = thesis::score_saved_split(
                view, feats, "hc", cfg, scorer, train_rows, test_rows, sr, trained.model_path);
            EXPECT_EQ(scored.train_ms, 0.0);
            EXPECT_EQ(scored.eer, trained.eer);
            EXPECT_EQ(scored.auc, trained.auc);
            ASSERT_TRUE(scored.snorm.has_value());
            EXPECT_EQ(scored.snorm->eer_snorm, trained.snorm->eer_snorm);
            EXPECT_EQ(scored.snorm->mean_cohort_score, trained.snorm->mean_cohort_score);
            ASSERT_TRUE(scored.energy.has_value());
            EXPECT_EQ(scored.energy->nj, trained.energy->nj);

            // Refusals: missing model, wrong residual_shortcut, wrong shape.
            EXPECT_THROW(
                (void) thesis::score_saved_split(
                    view, feats, "hc", cfg, scorer, train_rows, test_rows, sr, tmp + "/nope.bin"),
                std::runtime_error);
            auto wrong_flag = cfg;
            wrong_flag.classifier.residual_shortcut = !shortcut;
            EXPECT_THROW((void) thesis::score_saved_split(view,
                             feats,
                             "hc",
                             wrong_flag,
                             scorer,
                             train_rows,
                             test_rows,
                             sr,
                             trained.model_path),
                std::invalid_argument);
            auto wrong_shape = cfg;
            wrong_shape.classifier.layer_spec = {
                "linear:16:relu", "residual:2", "linear:N_speakers:identity"};
            EXPECT_THROW((void) thesis::score_saved_split(view,
                             feats,
                             "hc",
                             wrong_shape,
                             scorer,
                             train_rows,
                             test_rows,
                             sr,
                             trained.model_path),
                std::invalid_argument);
        }
    }

    // Cosine refusal.
    thesis::ThesisConfig cos_cfg = thesis::test::phase00("voice");
    cos_cfg.paraconsistent.enabled = false;
    cos_cfg.classifier.enabled = true;
    cos_cfg.classifier.type = "cosine";
    cos_cfg.classifier.text_mode = "dependent";
    cos_cfg.training.k_folds = 2;
    cos_cfg.training.standardize_features = true;
    cos_cfg.degradation.enabled = false;
    cos_cfg.selection.enabled = false;
    thesis::test::set_handcrafted(cos_cfg);
    thesis::SplitRun sr{0, 2, false, nullptr, 0};
    EXPECT_THROW((void) thesis::score_saved_split(
                     view, feats, "hc", cos_cfg, scorer, train_rows, test_rows, sr, tmp + "/x.bin"),
        std::invalid_argument);
    std::filesystem::remove_all(tmp);
}

TEST(ScoreOnlyMode, TheHiddenLayerTakesThePlaceOfTheOutputLayer)
{
    thesis::FoldResult fold;
    fold.eer = 0.4;
    fold.auc = 0.6;
    fold.snorm = thesis::SnormMetrics{0.41, 0.61, 0.0, 0.0, 0.0, 3};
    EXPECT_THROW(thesis::score_by_hidden_layer(fold), std::runtime_error); // not scored
    fold.hidden = thesis::HiddenLayerScore{};
    fold.hidden->zero_embeddings = 3;
    EXPECT_THROW(thesis::score_by_hidden_layer(fold), std::runtime_error); // silent recordings
    fold.hidden->eer = 0.1;
    fold.hidden->auc = 0.9;
    fold.hidden->snorm = thesis::SnormMetrics{0.11, 0.91, 0.0, 0.0, 0.0, 7};
    EXPECT_THROW(thesis::score_by_hidden_layer(fold), std::runtime_error); // missing hidden energy
    thesis::InferenceEnergy he;
    he.nj = 1.25;
    fold.hidden->energy = he;
    thesis::score_by_hidden_layer(fold);
    EXPECT_DOUBLE_EQ(thesis::test::value_of(fold.energy).nj, 1.25);
    thesis::score_by_hidden_layer(fold);
    EXPECT_EQ(fold.eer, 0.1);
    EXPECT_EQ(fold.auc, 0.9);
    EXPECT_EQ(thesis::test::value_of(fold.snorm).eer_snorm, 0.11);
}

TEST(ScoreOnlyMode, LoadFoldChoicesRefusesStaleAndInvalid)
{
    namespace fs = std::filesystem;
    const fs::path tmp =
        fs::temp_directory_path() / ("thesis_fold_choices_gtest_" + std::to_string(::getpid()));
    fs::remove_all(tmp);
    fs::create_directories(tmp);
    const fs::path old_cwd = fs::current_path();
    fs::current_path(tmp);
    struct RestoreCwd
    {
        fs::path prev;
        fs::path dir;
        ~RestoreCwd()
        {
            fs::current_path(prev);
            fs::remove_all(dir);
        }
    } guard{old_cwd, tmp};

    // Known SHA-256 of "abc" = ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad
    const fs::path in_file = tmp / "a.txt";
    {
        std::ofstream os(in_file, std::ios::binary);
        os << "abc";
    }
    const std::string file_sha = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad";
    const std::string comb_sha = "641065b51358d6c475d161b79876d3653393f67ead92a0458384c40813245f0a";
    const auto choice = [](const std::string& layer, int grid_index)
    {
        return R"({"model_path": "m.bin", "summary_path": "run_summary.json", "layer": ")" + layer +
               R"(", "residual_shortcut": false, "surrogate": "sigmoid", "membrane_reset": "subtract",
               "snn_time_steps": 8, "test_eer": 0.25, "selection": {
                 "extractors": [{"label": "a", "d_penalized": 1.5}, {"label": "b", "d_penalized": 0.5}],
                 "extractor_index": 1, "param_count": 99, "hidden_grid_index": null, "fold_ms": 0.0,
                 "grid_index": )" +
               std::to_string(grid_index) + R"(,
                 "grid": [{"hidden_width": 8, "residual_blocks": 4, "learning_rate": 0.001,
                   "weight_decay": 0.0, "param_count": 99, "inner_eer": [0.1, 0.3],
                   "mean_inner_eer": 0.2, "inner_eer_snorm": [0.1, 0.1],
                   "mean_inner_eer_snorm": 0.1, "inner_eer_hidden": [],
                   "mean_inner_eer_hidden": null}]}})";
    };
    const std::string choice_body = choice("output", 0);
    auto write_json = [&](const fs::path& p, const std::string& s)
    {
        std::ofstream os(p);
        os << s;
    };

    // Positive check: C++ FIPS 180-4 SHA-256 matches Python hashlib.sha256 bit-for-bit.
    const fs::path good = tmp / "good.json";
    write_json(good,
        "{\"seed_rule\":\"tagged-v1\",\"inputs_sha256\":\"" + comb_sha +
            "\",\"inputs\":{\"a.txt\":\"" + file_sha + "\"},\"choices\":{\"k\":" + choice_body +
            "}}");
    const auto loaded = thesis::load_fold_choices(good.string(), "tagged-v1");
    ASSERT_EQ(loaded.size(), 1u);
    const thesis::FoldChoice& got = loaded.at("k");
    EXPECT_EQ(got.network.layer, "output");
    EXPECT_FALSE(got.network.residual_shortcut);
    EXPECT_EQ(got.network.residual_blocks, 4); // from the winning point
    EXPECT_EQ(got.network.snn_time_steps, 8);
    EXPECT_FALSE(got.network.activation.has_value());
    EXPECT_EQ(got.selection.extractors.size(), 2u);
    EXPECT_EQ(got.selection.extractor_index, 1u);
    EXPECT_EQ(got.selection.grid.at(0).mean_inner_eer, 0.2);
    EXPECT_EQ(got.test_eer, 0.25);

    // A winner outside its own list, and a layer that does not exist.
    for (const std::string& body : {choice("output", 1), choice("middle", 0)})
    {
        const fs::path wrong = tmp / "wrong.json";
        std::string text = R"({"seed_rule":"tagged-v1","inputs_sha256":")";
        text.append(comb_sha).append(R"(","inputs":{"a.txt":")").append(file_sha);
        text.append(R"("},"choices":{"k":)").append(body).append("}}");
        write_json(wrong, text);
        EXPECT_THROW(
            (void) thesis::load_fold_choices(wrong.string(), "tagged-v1"), std::runtime_error);
    }

    // Mutating the recorded input file turns the same fold_choices.json stale and refused.
    {
        std::ofstream os(in_file, std::ios::binary);
        os << "abd";
    }
    EXPECT_THROW((void) thesis::load_fold_choices(good.string(), "tagged-v1"), std::runtime_error);
    {
        std::ofstream os(in_file, std::ios::binary);
        os << "abc";
    }

    const fs::path bad_sha = tmp / "bad_sha.json";
    write_json(bad_sha,
        "{\"seed_rule\":\"tagged-v1\",\"inputs_sha256\":\"0000\",\"inputs\":{\"a.txt\":\"" +
            file_sha + "\"},\"choices\":{\"k\":" + choice_body + "}}");
    EXPECT_THROW(
        (void) thesis::load_fold_choices(bad_sha.string(), "tagged-v1"), std::runtime_error);

    const fs::path bad_rule = tmp / "bad_rule.json";
    write_json(bad_rule,
        "{\"seed_rule\":\"old-rule\",\"inputs_sha256\":\"0000\",\"inputs\":{\"a.txt\":\"" +
            file_sha + "\"},\"choices\":{\"k\":" + choice_body + "}}");
    EXPECT_THROW(
        (void) thesis::load_fold_choices(bad_rule.string(), "tagged-v1"), std::runtime_error);

    const fs::path no_inputs = tmp / "no_inputs.json";
    write_json(no_inputs,
        "{\"seed_rule\":\"tagged-v1\",\"inputs_sha256\":\"0000\",\"inputs\":{},\"choices\":{"
        "\"k\":" +
            choice_body + "}}");
    EXPECT_THROW(
        (void) thesis::load_fold_choices(no_inputs.string(), "tagged-v1"), std::runtime_error);

    const fs::path abs_in = tmp / "abs_in.json";
    write_json(abs_in,
        "{\"seed_rule\":\"tagged-v1\",\"inputs_sha256\":\"0000\",\"inputs\":{\"/tmp/x\":\"" +
            file_sha + "\"},\"choices\":{\"k\":" + choice_body + "}}");
    EXPECT_THROW(
        (void) thesis::load_fold_choices(abs_in.string(), "tagged-v1"), std::runtime_error);

    EXPECT_THROW((void) thesis::load_fold_choices((tmp / "missing.json").string(), "tagged-v1"),
        std::runtime_error);
}
