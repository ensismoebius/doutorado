#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <random>
#include <set>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>

#include "../include/Meeting01Cli.hpp"
#include "../include/Meeting01Dataset.hpp"
#include "../include/Meeting01Evaluation.hpp"
#include "../include/Meeting01EventCallback.hpp"
#include "../include/Meeting01Events.hpp"
#include "../include/Meeting01GaGenome.hpp"
#include "../include/Meeting01GaSearch.hpp"
#include "../include/Meeting01Metrics.hpp"
#include "../include/Meeting01Output.hpp"
#include "../include/Meeting01PerWindow.hpp"
#include "../include/Meeting01RecurrentGaFitness.hpp"
#include "../include/Meeting01RecurrentGaGenome.hpp"
#include "../include/Meeting01Runner.hpp"
#include "../include/Meeting01Training.hpp"
#include "../include/Meeting01TransformerGaFitness.hpp"
#include "../include/Meeting01TransformerGaGenome.hpp"
#include "Meeting01AeCommon.hpp"
#include "logging/Logger.hpp" // IWYU pragma: keep — provides NN_LOG_* macros
#include "models/autoencoder/ProtocolAutoencoder.hpp"
#include "nlohmann/json.hpp"
#include "progress/ProgressManager.hpp"
#include "serialization/NetworkSerializer.hpp"
#include "utility/progress.hpp"

using nn::models::autoencoder::AutoencoderConfig;
using nn::models::autoencoder::ProtocolAutoencoder;
using nn::models::autoencoder::ProtocolSpikingAutoencoder;

// Helper to extract sizes from layer specs
auto extract_layer_sizes(const std::vector<std::string>& specs)
{
    std::vector<int> sizes;
    for (const auto& spec : specs)
    {
        std::stringstream ss(spec);
        std::string token;
        std::vector<std::string> parts;
        while (std::getline(ss, token, ':'))
        {
            parts.push_back(token);
        }
        if (parts.size() >= 2 && parts[0] == "linear")
        {
            // Not a whole positive integer: refuse (it used to be skipped silently).
            std::size_t used = 0;
            int width = 0;
            try
            {
                width = std::stoi(parts[1], &used);
            }
            catch (const std::exception&)
            {
                used = 0;
            }
            if (used == 0 || used != parts[1].size() || width <= 0)
            {
                throw std::invalid_argument("layer spec '" + spec + "': width '" + parts[1] +
                                            "' is not a positive integer");
            }
            sizes.push_back(width);
        }
    }
    return sizes;
}

auto active_backend_name() -> std::string
{
#if defined(NN_BACKEND_DEVICE)
    return "device";
#else
    return "xtensor";
#endif
}

auto sanitize_name(const std::string& raw) -> std::string
{
    std::string out;
    out.reserve(raw.size());
    for (char c : raw)
    {
        if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') ||
            c == '-' || c == '_')
        {
            out.push_back(c);
        }
        else
        {
            out.push_back('_');
        }
    }
    return out.empty() ? std::string("artifact") : out;
}

auto save_state_dict_text(
    const std::filesystem::path& path, const std::map<std::string, nn::Tensor>& state_dict) -> bool
{
    std::ofstream out(path);
    if (!out.is_open())
    {
        return false;
    }

    out << "# LSTM state_dict dump (name rows cols values...)\n";
    for (const auto& [name, tensor] : state_dict)
    {
        out << name << ' ' << tensor.rows() << ' ' << tensor.cols();
        for (nn::Index r = 0; r < tensor.rows(); ++r)
        {
            for (nn::Index c = 0; c < tensor.cols(); ++c)
            {
                out << ' ' << tensor.at(r, c);
            }
        }
        out << '\n';
    }

    return out.good();
}

auto save_parameter_list_text(
    const std::filesystem::path& path, std::span<nn::Tensor*> parameters, const std::string& prefix)
    -> bool
{
    std::ofstream out(path);
    if (!out.is_open())
    {
        return false;
    }

    out << "# Parameter dump (name rows cols values...)\n";
    for (std::size_t i = 0; i < parameters.size(); ++i)
    {
        const nn::Tensor* tensor = parameters[i];
        if (tensor == nullptr)
        {
            continue;
        }

        out << prefix << '.' << i << ' ' << tensor->rows() << ' ' << tensor->cols();
        for (nn::Index r = 0; r < tensor->rows(); ++r)
        {
            for (nn::Index c = 0; c < tensor->cols(); ++c)
            {
                out << ' ' << tensor->at(r, c);
            }
        }
        out << '\n';
    }

    return out.good();
}

namespace meeting01
{

namespace
{

// The encodings the frame-consuming baselines may draw. At recurrent_time_steps = 1 only
// `direct` is defined (rate and latency coding need >= 2 steps), so the GA's encoding gene is
// narrowed to it -- stated here, not silently dropped inside the genome. Throws when the
// profile lists no usable encoding, instead of handing the GA an empty gene.
std::vector<std::string> recurrent_encoding_choices(const Meeting01Config& config)
{
    if (config.model.recurrent_time_steps >= 2) return config.evaluation.encodings;
    const auto& enc = config.evaluation.encodings;
    if (std::find(enc.begin(), enc.end(), "direct") == enc.end())
    {
        throw std::invalid_argument(
            "model.recurrent_time_steps = 1 allows only the 'direct' encoding for the "
            "LSTM/GRU/Transformer baselines, but evaluation.encodings has no 'direct'. Add "
            "'direct' to evaluation.encodings or set model.recurrent_time_steps >= 2.");
    }
    return {"direct"};
}

// The LSTM/GRU GA floors hidden_size at latent_dim (a narrower hidden layer would be the real
// bottleneck, not the profile's latent_dim). If the profile's max_hidden is below that floor
// the genome has no valid value: uniform_int_distribution(lo, hi) with lo > hi is undefined
// behaviour, which segfaulted a run. Fail loudly with the cause and the remedy instead.
void require_hidden_range(
    const Meeting01Config& config, int min_hidden, int max_hidden, const char* family)
{
    if (max_hidden >= min_hidden) return;
    throw std::invalid_argument(
        std::string("evaluation.ga.") + family + ".max_hidden (" + std::to_string(max_hidden) +
        ") is below the effective floor " + std::to_string(min_hidden) +
        " = max(min_hidden, model.latent_dim=" + std::to_string(config.model.latent_dim) +
        "), so no hidden size is valid. Raise max_hidden to at least " +
        std::to_string(min_hidden) + " or lower model.latent_dim.");
}

// Per-fold output filename stem: "<run_tag>_<dataset>_fold<f>" under nested LOSO,
// "<run_tag>" otherwise. The dataset segment keeps folds of FSDD / AudioMNIST /
// MIT-BIH from clobbering each other when each (dataset, fold) runs as its own
// process.
auto fold_output_tag(const Meeting01Config& c, const std::string& dataset) -> std::string
{
    std::string t = c.experiment.run_tag;
    if (c.dataset.cv_fold >= 0)
    {
        if (!dataset.empty()) t += "_" + dataset;
        t += "_fold" + std::to_string(c.dataset.cv_fold);
    }
    return t;
}

// Writes one of a fold's JSON manifests, stamped with kResultsFormat (Meeting01Output.hpp).
// An unwritable manifest stops the run: the post-processing scripts refuse a fold whose
// manifests are missing, so carrying on would only burn the fold's training time first.
void write_fold_manifest(const std::filesystem::path& path, nlohmann::json man)
{
    man["results_format"] = kResultsFormat;
    std::ofstream mf(path);
    if (!mf.is_open())
    {
        throw std::runtime_error("cannot write " + path.string() +
                                 ": check that dataset.results_dir exists and is writable.");
    }
    mf << man.dump(2);
    if (!mf) throw std::runtime_error("write failed (disk full?): " + path.string());
}

// Serializes a completed ResultRow as a `config_end` event for the live monitor.
// `config_id` / `role` identify the training; every RunMetrics field is passed
// through at full precision (NaN → null). No-op when the events sink is closed.
void emit_config_end(const ResultRow& row, const std::string& config_id, const std::string& role)
{
    ExperimentEvents::instance().emit("config_end",
        {{"config_id", config_id},
            {"model", row.model},
            {"encoding", row.encoding},
            {"role", role},
            {"architecture", row.architecture},
            {"hyperparams",
                row.model == "snn-ae" ? nlohmann::json{{"v_th", row.v_th},
                                            {"alpha", row.alpha},
                                            {"architecture", row.architecture}}
                                      : nlohmann::json::object()},
            {"run_id", row.run_id},
            {"seed", row.seed},
            {"split", row.split},
            {"cv_fold", row.cv_fold},
            {"metrics",
                {{"mse", jnum(row.metrics.mse)},
                    {"mae", jnum(row.metrics.mae)},
                    {"r2", jnum(row.metrics.r2)},
                    {"precision", jnum(row.metrics.precision)},
                    {"recall", jnum(row.metrics.recall)},
                    {"f1", jnum(row.metrics.f1)},
                    {"spike_rate", jnum(row.metrics.spike_rate)},
                    {"arith_energy_nj", jnum(row.metrics.arith_energy_nj)},
                    {"energy_nj", jnum(row.metrics.energy_nj)},
                    {"energy_ops_nj", jnum(row.metrics.energy_ops_nj)},
                    {"energy_mem_nj", jnum(row.metrics.energy_mem_nj)},
                    {"mem_accesses", jnum(row.metrics.mem_accesses)},
                    {"energy_nj_sram8k", jnum(row.metrics.energy_nj_sram8k)},
                    {"energy_nj_sram32k", jnum(row.metrics.energy_nj_sram32k)},
                    {"energy_nj_sram1m", jnum(row.metrics.energy_nj_sram1m)},
                    {"energy_nj_as_executed", jnum(row.metrics.energy_nj_as_executed)},
                    {"train_ms", jnum(row.metrics.train_ms)},
                    {"infer_ms", jnum(row.metrics.infer_ms)},
                    {"param_count", row.metrics.parameter_count},
                    {"macs", row.metrics.macs},
                    {"acs", jnum(row.metrics.acs)}}}});
}

// Resolved output locations for one experiment run: raw metrics/summary files, saved model
// dumps, and resume checkpoints.
struct OutputDirs
{
    std::filesystem::path out_dir;
    std::filesystem::path models_dir;
};

// Resolves `out_dir` (falling back to plain "results" when the implicit source-tree
// location doesn't exist in this checkout — only the *implicit*, empty results_dir path
// may fall back; an explicit results_dir is always honored), then creates it and the
// models/checkpoints subdirectories.
OutputDirs resolve_output_dirs(const Meeting01Config& config)
{
    std::filesystem::path out_dir = config.dataset.results_dir.empty()
                                        ? source_results_dir()
                                        : std::filesystem::path(config.dataset.results_dir);

    // Only the *implicit* (empty results_dir) path may fall back: source_results_dir()
    // points into the source tree and may not exist in this checkout. An explicit
    // results_dir (e.g. "results/meeting01") is always honored and created below —
    // otherwise a fresh checkout without that subdir would silently divert output to
    // plain "results/".
    if (config.dataset.results_dir.empty() && !std::filesystem::exists(out_dir))
    {
        out_dir = std::filesystem::path("results");
    }

    std::filesystem::create_directories(out_dir);
    const std::filesystem::path models_dir =
        out_dir / "models" / sanitize_name(config.experiment.run_tag);
    if (config.dataset.save_models)
    {
        std::filesystem::create_directories(models_dir);
    }

    return {out_dir, models_dir};
}

// Maps an evaluation.baselines family token to (model config, arch label used in the
// result row / checkpoint key).
struct BaselineFamily
{
    std::string token; // "lstm-ae" | "gru-ae" | "transformer-ae"
    std::string arch;  // "lstm"    | "gru"    | "transformer"
};

// Builds one ResultRow for a baseline family on a given split partition.
auto make_baseline_row(const Meeting01Config& config,
    const std::string& backend_name,
    const std::string& dataset_name,
    const BaselineFamily& fam,
    const std::string& encoding,
    int run_id,
    std::uint32_t run_seed,
    std::size_t cfg_hash,
    const std::string& split_name,
    const RunMetrics& metrics) -> ResultRow
{
    ResultRow row{backend_name,
        config.experiment.run_tag,
        dataset_name,
        fam.token,
        encoding,
        fam.arch,
        1,
        0.0f,
        0.0f,
        run_id + 1,
        run_seed,
        cfg_hash,
        metrics};
    row.split = split_name;
    row.cv_fold = config.dataset.cv_fold;
    return row;
}

// Summary of one family's GA winner, returned by run_snn_ga_search /
// run_lstm_ga_search / run_gru_ga_search / run_transformer_ga_search so the per-run_id
// loop (run_comparative_experiment) can compare the 4 winners at the end and record
// which family is best overall — same ordering pick_winner already uses within a single
// family's Pareto front: val_mse first, inference_cost as the tie-break.
struct FamilyWinnerSummary
{
    std::string family_token; // "snn-ae" | "lstm-ae" | "gru-ae" | "transformer-ae"
    float val_mse = 0.0F;
    std::size_t inference_cost = 0;
    // The winning genome's layer widths (the last one is the latent). Filled by the SNN search
    // only: the matched ANN control copies it.
    std::vector<int> encoder_widths = {};
};

/** Writes the encoder/decoder parameter dumps for one SNN model, when model saving is
 *  configured. `role_tag` ("combo" for a GA-evaluated candidate genome, "final" for the
 *  retrained winner) plus the fold index keep the ~18 nested-LOSO processes from
 *  colliding on the same filename. */
void save_snn_combo_models(const Meeting01Config& config,
    const std::string& dataset_name,
    const std::string& encoding,
    const std::string& architecture,
    float voltage_threshold,
    float alpha,
    int run_id,
    const std::filesystem::path& models_dir,
    ProtocolSpikingAutoencoder& snn_model,
    const std::string& role_tag = "combo")
{
    if (!config.dataset.save_models)
    {
        return;
    }

    const std::string base_name = sanitize_name(
        config.experiment.run_tag + "_snn_" + role_tag + "_" + dataset_name + "_" + encoding + "_" +
        architecture + "_vth" + std::to_string(voltage_threshold) + "_a" + std::to_string(alpha) +
        "_fold" + std::to_string(config.dataset.cv_fold) + "_run" + std::to_string(run_id + 1));
    const std::filesystem::path encoder_txt = models_dir / (base_name + "_encoder_params.txt");
    const std::filesystem::path decoder_txt = models_dir / (base_name + "_decoder_params.txt");
    const bool enc_ok =
        save_parameter_list_text(encoder_txt, snn_model.encoder_.params(), "encoder");
    const bool dec_ok =
        save_parameter_list_text(decoder_txt, snn_model.decoder_.params(), "decoder");
    if (!enc_ok || !dec_ok)
    {
        NN_LOG_WARN("[comparative] failed to save SNN model artifacts for " + base_name);
    }

    // Binary .npz alongside the text dumps: the SNN AE encoder_/decoder_ are plain
    // nn::Sequential of Linear/Lif, which NetworkSerializer round-trips exactly. This is
    // the artifact nn_microscope.meeting01.snn_ae_forward reloads to reproduce a window's
    // latent + reconstruction for the inspection GUI without retraining (FIXME §19, §20).
    const bool enc_npz = NetworkSerializer::saveNetwork(
        snn_model.encoder_, (models_dir / (base_name + "_encoder.npz")).string());
    const bool dec_npz = NetworkSerializer::saveNetwork(
        snn_model.decoder_, (models_dir / (base_name + "_decoder.npz")).string());
    if (!enc_npz || !dec_npz)
    {
        NN_LOG_WARN("[comparative] failed to save SNN model .npz for " + base_name);
    }
}

// Recording-disjoint early-stopping monitor carved from `train` for the nested-LOSO
// final fit. The selected config is retrained on (train \ monitor) ∪ val and
// early-stopped on `monitor`, so the test speaker still never influences any weight or
// stopping decision. Whole recordings move together (adjacent same-recording windows
// are correlated); selection is seeded for reproducibility.
struct MonitorCarve
{
    std::vector<Tensor> fit_samples;          // (train \ monitor)
    std::vector<Tensor> monitor_samples;      // carved early-stopping set
    std::vector<WindowMetadata> fit_meta;     // parallel to fit_samples
    std::vector<WindowMetadata> monitor_meta; // parallel to monitor_samples
};

auto carve_recording_disjoint_monitor(const std::vector<Tensor>& train_samples,
    const std::vector<WindowMetadata>& train_meta,
    std::size_t target_monitor_count,
    std::uint32_t seed) -> MonitorCarve
{
    std::map<int, std::vector<std::size_t>> by_recording;
    for (std::size_t i = 0; i < train_meta.size(); ++i)
        by_recording[train_meta[i].recording_id].push_back(i);

    std::vector<int> recordings;
    recordings.reserve(by_recording.size());
    for (const auto& [rid, idx] : by_recording) recordings.push_back(rid);
    std::mt19937 rng(seed != 0u ? seed : 42u);
    std::shuffle(recordings.begin(), recordings.end(), rng);

    std::vector<char> is_monitor(train_samples.size(), 0);
    std::size_t taken = 0;
    for (int rid : recordings)
    {
        if (taken >= target_monitor_count) break;
        for (std::size_t i : by_recording[rid])
        {
            is_monitor[i] = 1;
            ++taken;
        }
    }

    MonitorCarve out;
    for (std::size_t i = 0; i < train_samples.size(); ++i)
    {
        if (is_monitor[i] != 0)
        {
            out.monitor_samples.push_back(train_samples[i]);
            out.monitor_meta.push_back(train_meta[i]);
        }
        else
        {
            out.fit_samples.push_back(train_samples[i]);
            out.fit_meta.push_back(train_meta[i]);
        }
    }
    return out;
}

// What a winner's final fit cost, for 00_meeting01_prevalidation_report.py: train_ms is the
// whole fit (epochs_run epochs over fit_windows windows, one window per step), infer_ms one
// forward pass over each of the monitor_windows windows. The test rows carry the same two
// times without the counts, which a per-step or per-window figure needs.
auto final_fit_json(std::size_t fit_windows,
    std::size_t monitor_windows,
    const EpochHistory& history,
    float train_ms,
    float infer_ms) -> nlohmann::json
{
    return {{"fit_windows", fit_windows},
        {"monitor_windows", monitor_windows},
        {"epochs_run", history.epoch_nums.size()},
        {"train_ms", train_ms},
        {"monitor_infer_ms", infer_ms}};
}

// Shared nested-LOSO final-fit + test-evaluate + manifest routine for one baseline
// family's GA winner (LSTM-AE / GRU-AE / Transformer-AE). All three are frame-consuming
// AEs sharing train_ae/evaluate_ae/per_window_errors_ae (Meeting01AeCommon.hpp), so only
// the model itself and its genome-derived cost differ between families — the caller
// builds `model` from the winning genome (to_lstm_cfg/to_gru_cfg/to_transformer_cfg) and
// passes its true MAC estimate; this function is everything IDENTICAL across the three
// (retrain on train ∪ val, early-stop on a recording-disjoint monitor carve, test-
// evaluate, checkpoint, save, manifest) — the baseline-arm analogue of
// finalize_snn_selection, minus the SNN's architecture-family/encoder-widths axes since
// a baseline's shape is fully described by `model` and `selected_hyperparams`.
template <typename Model>
void finalize_baseline_selection(const Meeting01Config& config,
    const DatasetSplit& split,
    const std::string& dataset_name,
    const BaselineFamily& fam,
    const std::string& encoding,
    int run_id,
    std::uint32_t run_seed,
    const std::string& backend_name,
    std::size_t cfg_hash,
    const std::filesystem::path& models_dir,
    Model& model,
    const ModelCost& cost,
    const nlohmann::json& selected_hyperparams,
    const nlohmann::json& candidates_json,
    float val_mse,
    std::vector<ResultRow>& all_rows,
    std::vector<PerWindowError>& pw_rows)
{
    if (split.test_samples.empty()) return;

    const std::string final_config_id =
        make_config_id(fam.token, encoding, fam.arch + "_final", 0.0f, 0.0f, run_seed, run_id + 1);
    ExperimentEvents::instance().emit("config_selected",
        {{"config_id", final_config_id},
            {"encoding", encoding},
            {"run_id", run_id + 1},
            {"seed", run_seed},
            {"selection_metric", "val_mse"},
            {"selected", selected_hyperparams}});

    // No test-row restore (removed 2026-11-02, option B of the cross-review): resuming a
    // cut-short fold re-searches a finished run anyway (the GA deletes its artifacts on
    // completion), the restored row brought no per-window rows (so 04_ refused the fold), and
    // its key did not identify the winner (no hyperparameters; for the SNN-AE no T or widths,
    // v_th / alpha rounded). Every run's test row and per-window rows are recomputed.

    {
        EventContext evctx;
        evctx.config_id = final_config_id;
        evctx.model = fam.token;
        evctx.encoding = encoding;
        evctx.role = fam.arch + "_final";
        evctx.hyperparams = selected_hyperparams;
        evctx.run_id = run_id + 1;
        evctx.seed = run_seed;
        evctx.max_epochs = config.training.epochs;
        evctx.lr = config.training.learning_rate;
        evctx.lr_biophysical = config.training.learning_rate_biophysical;
        evctx.early_stop_patience = config.training.early_stop_patience;
        ExperimentEvents::instance().set_pending_context(evctx);
    }

    // Retrain the selected genome on (train \ monitor) ∪ val, early-stopping on the
    // carved recording-disjoint monitor — identical discipline to finalize_snn_selection:
    // the test speaker never enters any fit.
    const MonitorCarve carve = carve_recording_disjoint_monitor(
        split.train_samples, split.train_meta, split.val_samples.size(), run_seed);

    std::vector<Tensor> fit_samples = carve.fit_samples;
    fit_samples.insert(fit_samples.end(), split.val_samples.begin(), split.val_samples.end());
    std::vector<WindowMetadata> fit_meta = carve.fit_meta;
    fit_meta.insert(fit_meta.end(), split.val_meta.begin(), split.val_meta.end());

    float train_ms = 0.0f;
    float infer_ms = 0.0f;
    const TrainResult final_train = train_ae(model,
        config,
        fit_samples,
        carve.monitor_samples,
        fit_meta,
        carve.monitor_meta,
        encoding,
        run_seed,
        static_cast<std::size_t>(run_id),
        static_cast<std::size_t>(config.experiment.repeats),
        fam.token + " final: encoding=" + encoding,
        fam.token + " (final)",
        cost,
        train_ms,
        infer_ms);

    RunMetrics test_metrics = evaluate_ae(model,
        split.test_samples,
        split.test_meta,
        std::vector<int>(split.test_samples.size(), 0),
        config.training.max_reconstruct_mean_deviation,
        cost,
        parameter_count(model.params()),
        encoding,
        run_seed,
        infer_ms,
        config.model.lstm_frame_size,
        config.model.recurrent_time_steps);
    // evaluate_ae only scores; the final fit's training time is train_ae's to report (as
    // finalize_snn_selection does). Without this every baseline test row said train_ms 0,
    // and 02_ bolded that 0 as the fastest training in the paper's cost table.
    test_metrics.train_ms = train_ms;
    test_metrics.train_mse = mean_window_mse(per_window_errors_ae(model,
        fit_samples,
        fit_meta,
        encoding,
        run_seed,
        config.model.lstm_frame_size,
        config.model.recurrent_time_steps,
        PerWindowError{}));

    all_rows.push_back(make_baseline_row(config,
        backend_name,
        dataset_name,
        fam,
        encoding,
        run_id,
        run_seed,
        cfg_hash,
        "test",
        test_metrics));
    emit_config_end(all_rows.back(), final_config_id, fam.arch + "_final");

    if (config.dataset.save_models)
    {
        const std::string base_name =
            sanitize_name(config.experiment.run_tag + "_" + fam.arch + "_" + dataset_name + "_" +
                          encoding + "_fold" + std::to_string(config.dataset.cv_fold) + "_run" +
                          std::to_string(run_id + 1) + "_final");
        if (!save_state_dict_text(models_dir / (base_name + "_state_dict.txt"), model.state_dict()))
        {
            NN_LOG_WARN(
                "[comparative] failed to save " + fam.token + " state_dict for " + base_name);
        }
    }

    {
        PerWindowError proto;
        proto.model = fam.token;
        proto.encoding = encoding;
        proto.architecture = fam.arch;
        proto.run_id = run_id + 1;
        proto.seed = run_seed;
        proto.cv_fold = config.dataset.cv_fold;
        proto.split = "test";
        auto pw = per_window_errors_ae(model,
            split.test_samples,
            split.test_meta,
            encoding,
            run_seed,
            config.model.lstm_frame_size,
            config.model.recurrent_time_steps,
            proto);
        pw_rows.insert(pw_rows.end(), pw.begin(), pw.end());
    }

    // Model-selection provenance manifest — same rationale as finalize_snn_selection's:
    // proves the choice used inner-val only, and records every genome the GA evaluated.
    if (!config.dataset.results_dir.empty())
    {
        nlohmann::json man;
        man["dataset"] = dataset_name;
        man["cv_fold"] = config.dataset.cv_fold;
        man["encoding"] = encoding;
        man["run_id"] = run_id + 1;
        man["seed"] = run_seed;
        man["selection_split"] = "val (speaker " + split.val_speaker + ")";
        man["selection_metric"] = "val_mse";
        man["test_speaker"] = split.test_speaker;
        man["selected"] = selected_hyperparams;
        man["selected"]["encoding"] = encoding;
        man["selected"]["val_mse"] = val_mse;
        man["candidates"] = candidates_json;
        man["final_fit"] = final_fit_json(fit_samples.size(),
            carve.monitor_samples.size(),
            final_train.history,
            train_ms,
            infer_ms);
        const std::filesystem::path man_path =
            std::filesystem::path(config.dataset.results_dir) /
            (fold_output_tag(config, dataset_name) + "_" + fam.token + "_run" +
                std::to_string(run_id + 1) + "_model_selection_manifest.json");
        write_fold_manifest(man_path, std::move(man));
    }
}

// The GA-selected SNN-AE candidate, ready for the nested-LOSO final fit.
// `encoder_widths` is the winning genome's free-form layer widths (see
// Meeting01GaGenome::to_ae_config) — always non-empty, since the GA is the only SNN
// architecture search mechanism (no grid/sweep path exists).
struct SnnSelection
{
    std::string architecture;
    // Which encoding this candidate was trained under. `encoding` is a GA gene, so
    // candidates in one search differ in it; omitting it from the provenance manifest
    // made every candidate look like it shared the winner's encoding, and made the
    // GA's encoding-selection frequency — the SNN-side replacement for the old
    // per-encoding comparison — impossible to audit.
    std::string encoding;
    float v_th = 0.0F;
    float alpha = 0.0F;
    float val_mse = 0.0F;
    std::vector<int> encoder_widths;
    int time_steps = 0; // the genome's T, a gene like the others
};

// Nested-LOSO final fit for the GA-selected SNN-AE: retrain `best` on
// (train \ monitor) ∪ val, early-stop on the carved recording-disjoint monitor,
// evaluate once on the held-out test speaker, checkpoint/save/manifest. `candidates` is
// only used for the model-selection provenance manifest (every genome the GA
// evaluated, not just the winner).
void finalize_snn_selection(const Meeting01Config& config,
    const DatasetSplit& split,
    const std::string& dataset_name,
    const std::string& encoding,
    int run_id,
    std::uint32_t run_seed,
    const std::string& backend_name,
    std::size_t cfg_hash,
    const std::filesystem::path& models_dir,
    const SnnSelection& best,
    const std::vector<SnnSelection>& candidates,
    std::vector<ResultRow>& all_rows,
    std::vector<PerWindowError>& pw_rows)
{
    if (split.test_samples.empty()) return;

    // The winner's own T: the retrain, the test evaluation and the per-window errors all read
    // model.time_steps from this copy (config itself keeps the profile's fixed-T default).
    const Meeting01Config config_t = with_snn_time_steps(config, best.time_steps);

    const std::string final_config_id = make_config_id(
        "snn-ae", encoding, "snn_final", best.v_th, best.alpha, run_seed, run_id + 1);
    ExperimentEvents::instance().emit("config_selected",
        {{"config_id", final_config_id},
            {"encoding", encoding},
            {"run_id", run_id + 1},
            {"seed", run_seed},
            {"selection_metric", "val_mse"},
            {"selected",
                {{"architecture", best.architecture},
                    {"v_th", best.v_th},
                    {"alpha", best.alpha},
                    {"time_steps", best.time_steps},
                    {"val_score", jnum(best.val_mse)}}}});

    // No test-row restore (removed 2026-11-02, option B of the cross-review): resuming a
    // cut-short fold re-searches a finished run anyway (the GA deletes its artifacts on
    // completion), the restored row brought no per-window rows (so 04_ refused the fold), and
    // its key did not identify the winner (no hyperparameters; for the SNN-AE no T or widths,
    // v_th / alpha rounded). Every run's test row and per-window rows are recomputed.

    {
        EventContext evctx;
        evctx.config_id = final_config_id;
        evctx.model = "snn-ae";
        evctx.encoding = encoding;
        evctx.role = "snn_final";
        evctx.hyperparams = {{"v_th", best.v_th},
            {"alpha", best.alpha},
            {"architecture", best.architecture},
            {"time_steps", best.time_steps}};
        evctx.run_id = run_id + 1;
        evctx.seed = run_seed;
        evctx.max_epochs = config.training.epochs;
        evctx.lr = config.training.learning_rate;
        evctx.lr_biophysical = config.training.learning_rate_biophysical;
        evctx.early_stop_patience = config.training.early_stop_patience;
        ExperimentEvents::instance().set_pending_context(evctx);
    }

    // Retrain the selected config on (train \ monitor) ∪ val, early-stopping on the
    // carved recording-disjoint monitor. The test speaker never enters any fit.
    const MonitorCarve carve = carve_recording_disjoint_monitor(
        split.train_samples, split.train_meta, split.val_samples.size(), run_seed);

    std::vector<Tensor> fit_samples = carve.fit_samples;
    fit_samples.insert(fit_samples.end(), split.val_samples.begin(), split.val_samples.end());
    std::vector<WindowMetadata> fit_meta = carve.fit_meta;
    fit_meta.insert(fit_meta.end(), split.val_meta.begin(), split.val_meta.end());

    AutoencoderConfig snn_config =
        make_snn_cfg(config_t, best.alpha, best.v_th, best.encoder_widths);
    snn_config.initializer_seed = run_seed;
    snn_config.initializer_sampler_type =
        "comparative-final|" + dataset_name + "|" + encoding + "|" + best.architecture + "|" +
        std::to_string(best.v_th) + "|" + std::to_string(best.alpha) + "|T" +
        std::to_string(best.time_steps);
    ProtocolSpikingAutoencoder snn_model(snn_config);

    float train_ms = 0.0f;
    float infer_ms = 0.0f;
    const TrainResult final_train = train_with_early_stopping_snn(snn_model,
        config_t,
        fit_samples,
        carve.monitor_samples,
        fit_meta,
        carve.monitor_meta,
        std::vector<int>(carve.monitor_samples.size(), 0),
        encoding,
        best.architecture,
        best.alpha,
        best.v_th,
        run_seed,
        static_cast<std::size_t>(run_id),
        static_cast<std::size_t>(config.experiment.repeats),
        train_ms,
        infer_ms);

    const std::vector<int> sizes = best.encoder_widths.empty()
                                       ? extract_layer_sizes(config.model.encoder_layer_spec)
                                       : best.encoder_widths;

    RunMetrics test_metrics = evaluate_snn(snn_model,
        split.test_samples,
        split.test_meta,
        std::vector<int>(split.test_samples.size(), 0),
        config.training.max_reconstruct_mean_deviation,
        parameter_count(snn_model.params()),
        encoding,
        best.architecture,
        best.alpha,
        best.v_th,
        run_seed,
        infer_ms,
        config_t.model.time_steps,
        snn_output_steps(config_t));
    test_metrics.train_ms = train_ms;
    test_metrics.train_mse = mean_window_mse(per_window_errors_snn(snn_model,
        fit_samples,
        fit_meta,
        encoding,
        best.architecture,
        best.alpha,
        best.v_th,
        run_seed,
        config_t.model.time_steps,
        snn_output_steps(config_t),
        PerWindowError{}));

    ResultRow test_row{backend_name,
        config.experiment.run_tag,
        dataset_name,
        "snn-ae",
        encoding,
        best.architecture,
        static_cast<int>(sizes.size()),
        best.v_th,
        best.alpha,
        run_id + 1,
        run_seed,
        cfg_hash,
        test_metrics};
    test_row.split = "test";
    test_row.cv_fold = config.dataset.cv_fold;
    all_rows.push_back(test_row);
    emit_config_end(all_rows.back(), final_config_id, "snn_final");

    // Persist the retrained winner: this is the model whose held-out test metrics feed
    // the paper, and the one the inspection GUI most needs.
    save_snn_combo_models(config,
        dataset_name,
        encoding,
        best.architecture,
        best.v_th,
        best.alpha,
        run_id,
        models_dir,
        snn_model,
        "final");

    {
        PerWindowError proto;
        proto.model = "snn-ae";
        proto.encoding = encoding;
        proto.architecture = best.architecture;
        proto.v_th = best.v_th;
        proto.alpha = best.alpha;
        proto.run_id = run_id + 1;
        proto.seed = run_seed;
        proto.cv_fold = config.dataset.cv_fold;
        proto.split = "test";
        auto pw = per_window_errors_snn(snn_model,
            split.test_samples,
            split.test_meta,
            encoding,
            best.architecture,
            best.alpha,
            best.v_th,
            run_seed,
            config_t.model.time_steps,
            snn_output_steps(config_t),
            proto);
        pw_rows.insert(pw_rows.end(), pw.begin(), pw.end());
    }

    // Model-selection provenance manifest: proves the choice used inner-val only.
    if (!config.dataset.results_dir.empty())
    {
        nlohmann::json man;
        man["dataset"] = dataset_name;
        man["cv_fold"] = config.dataset.cv_fold;
        man["encoding"] = encoding;
        man["run_id"] = run_id + 1;
        man["seed"] = run_seed;
        man["selection_split"] = "val (speaker " + split.val_speaker + ")";
        man["selection_metric"] = "val_mse";
        man["time_steps"] = best.time_steps;
        man["test_speaker"] = split.test_speaker;
        // `encoder_widths` and `encoding` are what actually make this manifest a
        // reproducibility record rather than a log line: the GA searches a free-form
        // architecture AND its encoding, so without both the published network cannot
        // be rebuilt from the manifest. The top-level "encoding" key above and
        // `selected.encoding` below are always equal (this function's only caller,
        // run_snn_ga_search, passes winner.genome.encoding as `encoding` itself) --
        // both are the winning genome's own gene, not a grid-search sweep label.
        // (This comment used to describe a pre-2026-09-22 grid-search caller that
        // looped over encodings externally; that caller no longer exists.)
        man["selected"] = {{"architecture", best.architecture},
            {"encoding", best.encoding},
            {"encoder_widths", best.encoder_widths},
            {"v_th", best.v_th},
            {"alpha", best.alpha},
            {"time_steps", best.time_steps},
            {"val_mse", best.val_mse}};
        for (const auto& c : candidates)
            man["candidates"].push_back({{"architecture", c.architecture},
                {"encoding", c.encoding},
                {"encoder_widths", c.encoder_widths},
                {"v_th", c.v_th},
                {"alpha", c.alpha},
                {"time_steps", c.time_steps},
                {"val_mse", c.val_mse}});
        man["final_fit"] = final_fit_json(fit_samples.size(),
            carve.monitor_samples.size(),
            final_train.history,
            train_ms,
            infer_ms);
        const std::filesystem::path man_path =
            std::filesystem::path(config.dataset.results_dir) /
            (fold_output_tag(config, dataset_name) + "_" + encoding + "_run" +
                std::to_string(run_id + 1) + "_model_selection_manifest.json");
        write_fold_manifest(man_path, std::move(man));
    }
}

// Runs NSGA-II over the SNN-AE's own architecture (Meeting01GaSearch.hpp) for one
// (dataset, run_id) — the ONLY SNN architecture search mechanism (no grid/sweep exists).
// Evolves encoder_widths/encoding/architecture/v_th/alpha jointly. Called once per
// run_id, OUTSIDE the per-encoding baseline loop: the SNN's own encoding is a gene
// rather than an externally fixed sweep dimension, so there is no per-encoding SNN cell
// to loop over (baselines still run per encoding, unaffected — see Meeting01.md).
FamilyWinnerSummary run_snn_ga_search(const Meeting01Config& config,
    const DatasetSplit& split,
    const std::string& dataset_name,
    int run_id,
    std::uint32_t run_seed,
    const std::string& backend_name,
    std::size_t cfg_hash,
    const std::filesystem::path& models_dir,
    std::uint32_t run_bar,
    int& completed_runs,
    std::vector<ResultRow>& all_rows,
    std::vector<PerWindowError>& pw_rows)
{
    const auto& ga_cfg = config.evaluation.ga.snn;

    meeting01::ga::GenomeBounds bounds;
    bounds.min_layers = ga_cfg.min_layers;
    bounds.max_layers = ga_cfg.max_layers;
    bounds.min_width = ga_cfg.min_width;
    bounds.max_width = ga_cfg.max_width;
    bounds.voltage_threshold_min = ga_cfg.voltage_threshold_min;
    bounds.voltage_threshold_max = ga_cfg.voltage_threshold_max;
    bounds.alpha_min = ga_cfg.alpha_min;
    bounds.alpha_max = ga_cfg.alpha_max;
    std::tie(bounds.time_steps_min, bounds.time_steps_max) = snn_time_steps_range(config);
    bounds.encoding_choices = config.evaluation.encodings;
    bounds.architecture_choices = config.evaluation.snn_architectures;
    // Bottleneck fixed at the profile's latent_dim (never a gene — same rule as the 3
    // baseline families, see GenomeBounds::latent_dim's comment), NOT bounds.max_width:
    // build_snn_decoder's first layer always expects exactly cfg.model.latent_dim
    // input features regardless of what the genome draws, so leaving this unset (the
    // struct default of 32) would silently diverge from a profile using a different
    // latent_dim.
    bounds.latent_dim = config.model.latent_dim;

    meeting01::ga::GaSearchConfig search_cfg;
    search_cfg.population_size = ga_cfg.population_size;
    search_cfg.generations = ga_cfg.generations;
    search_cfg.crossover_prob = ga_cfg.crossover_prob;
    search_cfg.mutation_prob = ga_cfg.mutation_prob;
    search_cfg.tournament_k = ga_cfg.tournament_k;
    search_cfg.winner_seeds = ga_cfg.winner_seeds;
    search_cfg.seed = ga_cfg.seed;
    search_cfg.stream = dataset_name + "_fold" + std::to_string(config.dataset.cv_fold);
    search_cfg.bounds = bounds;
    search_cfg.results_dir = config.dataset.results_dir;
    search_cfg.run_tag = config.experiment.run_tag + "_" + dataset_name + "_fold" +
                         std::to_string(config.dataset.cv_fold) + "_run" +
                         std::to_string(run_id + 1);
    search_cfg.checkpoint_every_generations = ga_cfg.checkpoint_every_generations;
    search_cfg.config_hash = checkpoint_hash(cfg_hash, split);

    // `Ind` is given explicitly: it cannot be deduced from the callback argument alone
    // (a raw lambda converting to std::function<void(const Ind&)> is a non-deduced
    // context in template argument deduction), so every run_ga_search call site names
    // its individual type — the same reason each family's orchestration function below
    // does too.
    const auto ga_result =
        meeting01::ga::run_ga_search<meeting01::ga::Meeting01GaIndividual>(config,
            split,
            search_cfg,
            run_seed,
            [&](const meeting01::ga::Meeting01GaIndividual&)
            {
                nn::progress::ProgressManager::instance().update_bar(
                    run_bar, static_cast<float>(++completed_runs));
            });

    const auto& winner = meeting01::ga::pick_winner(ga_result);

    const SnnSelection best{winner.genome.architecture,
        winner.genome.encoding,
        winner.genome.voltage_threshold,
        winner.genome.alpha,
        winner.val_mse,
        winner.genome.encoder_widths,
        winner.genome.time_steps};

    std::vector<SnnSelection> candidates;
    candidates.reserve(ga_result.history.size());
    for (const auto& ind : ga_result.history)
        candidates.push_back({ind.genome.architecture,
            ind.genome.encoding,
            ind.genome.voltage_threshold,
            ind.genome.alpha,
            ind.val_mse,
            ind.genome.encoder_widths,
            ind.genome.time_steps});

    finalize_snn_selection(config,
        split,
        dataset_name,
        winner.genome.encoding,
        run_id,
        run_seed,
        backend_name,
        cfg_hash,
        models_dir,
        best,
        candidates,
        all_rows,
        pw_rows);

    return FamilyWinnerSummary{
        "snn-ae", winner.val_mse, winner.inference_cost, winner.genome.encoder_widths};
}

// Multiply-accumulates of one forward pass of the matched ANN (dense layers only): window ->
// widths... -> latent -> widths reversed -> window.
std::size_t estimate_ann_macs(int window_size, const std::vector<int>& encoder_widths)
{
    std::vector<int> dims{window_size};
    dims.insert(dims.end(), encoder_widths.begin(), encoder_widths.end());
    for (std::size_t i = encoder_widths.size() - 1; i-- > 0;) dims.push_back(encoder_widths[i]);
    dims.push_back(window_size);
    std::size_t macs = 0;
    for (std::size_t i = 0; i + 1 < dims.size(); ++i)
        macs += static_cast<std::size_t>(dims[i]) * static_cast<std::size_t>(dims[i + 1]);
    return macs;
}

// The matched ANN control (family "ann-ae"): the SNN GA winner's layer widths and the same
// layer specs, with a leaky-ReLU neuron where the SNN has a LIF one, fed the analog window once.
// It is NOT searched: giving it its own GA would change two things at once (neuron and widths),
// and the point of this arm is to isolate the neuron. The window is its own "frame" and there is
// one step, so it goes through the same train_ae / evaluate_ae / per-window path as the
// recurrent baselines, on a copy of the config that says so. Encoding is `direct`: rate and
// latency coding exist to give spikes a time axis, which an analog network does not have.
// Same final-fit protocol (train \ monitor + val, recording-disjoint early stopping, one test
// evaluation), so only the neuron differs from the SNN row.
void run_ann_twin(const Meeting01Config& config,
    const DatasetSplit& split,
    const std::string& dataset_name,
    int run_id,
    std::uint32_t run_seed,
    const std::string& backend_name,
    std::size_t cfg_hash,
    const std::filesystem::path& models_dir,
    const FamilyWinnerSummary& snn_winner,
    std::vector<ResultRow>& all_rows,
    std::vector<PerWindowError>& pw_rows)
{
    if (snn_winner.encoder_widths.empty())
        throw std::logic_error(
            "run_ann_twin: the SNN winner carries no encoder_widths, so there is nothing to "
            "copy. The 'ann-ae' arm must run after the SNN search of the same (dataset, run).");

    Meeting01Config ann_config = config;
    ann_config.model.lstm_frame_size = config.dataset.window_size;
    ann_config.model.recurrent_time_steps = 1;

    ProtocolAutoencoder model(make_ann_twin_cfg(config, snn_winner.encoder_widths, run_seed));
    // The ledger walks the network's own layers (one forward pass of a zero window: its cost
    // does not depend on the data); "direct" adds no encoder.
    ModelCost cost = frame_ae_cost(ann_config,
        "direct",
        estimate_ann_macs(config.dataset.window_size, snn_winner.encoder_widths),
        ann_ae_energy(model, config.dataset.window_size));
    cost.encoder_nj = ann_ae_encoder_energy(model, config.dataset.window_size).total_nj();

    const nlohmann::json selected_hyperparams{{"encoder_widths", snn_winner.encoder_widths},
        {"copied_from", "snn-ae winner of the same (dataset, fold, run)"},
        {"selection", "none: not searched, so there is no val_mse of its own"}};

    finalize_baseline_selection(ann_config,
        split,
        dataset_name,
        BaselineFamily{"ann-ae", "ann"},
        "direct",
        run_id,
        run_seed,
        backend_name,
        cfg_hash,
        models_dir,
        model,
        cost,
        selected_hyperparams,
        nlohmann::json::array(),
        std::numeric_limits<float>::quiet_NaN(),
        all_rows,
        pw_rows);
}

// Runs NSGA-II over the LSTM-AE's own architecture (hidden_size/num_layers/encoding)
// for one (dataset, run_id) — the baseline-arm analogue of run_snn_ga_search, now that
// every family (SNN and all three baselines) searches its own architecture instead of
// training at a profile-fixed shape (2026-09-22 scope change: the experiment's goal is
// "the best autoencoder, period", not "SNN vs three fixed baselines").
FamilyWinnerSummary run_lstm_ga_search(const Meeting01Config& config,
    const DatasetSplit& split,
    const std::string& dataset_name,
    int run_id,
    std::uint32_t run_seed,
    const std::string& backend_name,
    std::size_t cfg_hash,
    const std::filesystem::path& models_dir,
    std::uint32_t run_bar,
    int& completed_runs,
    std::vector<ResultRow>& all_rows,
    std::vector<PerWindowError>& pw_rows)
{
    const auto& ga_cfg = config.evaluation.ga.lstm;

    meeting01::ga::RecurrentGenomeBounds bounds;
    bounds.min_hidden = ga_cfg.min_hidden;
    bounds.max_hidden = ga_cfg.max_hidden;
    bounds.min_layers = ga_cfg.min_layers;
    bounds.max_layers = ga_cfg.max_layers;
    // Floor hidden_size at latent_dim (2026-09-23): LSTMAutoencoder projects hidden_size
    // (H) down to latent_dim (Z) via a separate enc_proj_ Linear(H, Z) -- if a genome
    // draws H < Z, that individual's REAL bottleneck is H, not the profile's latent_dim,
    // silently breaking the "every family compared through the same hole" guarantee
    // (the SNN's own repair_widths already enforces this via hidden_min =
    // max(min_width, latent_dim+1), see Meeting01GaGenome.cpp). ga_cfg.min_hidden is
    // left untouched in the profile; this only raises the EFFECTIVE floor for datasets
    // whose latent_dim exceeds it (EEG, 64) without over-constraining datasets where it
    // doesn't (audio, 16).
    bounds.min_hidden = std::max(bounds.min_hidden, config.model.latent_dim);
    require_hidden_range(config, bounds.min_hidden, bounds.max_hidden, "lstm");
    bounds.encoding_choices = recurrent_encoding_choices(config);

    meeting01::ga::GaSearchConfigT<meeting01::ga::RecurrentGenomeBounds> search_cfg;
    search_cfg.population_size = ga_cfg.population_size;
    search_cfg.generations = ga_cfg.generations;
    search_cfg.crossover_prob = ga_cfg.crossover_prob;
    search_cfg.mutation_prob = ga_cfg.mutation_prob;
    search_cfg.tournament_k = ga_cfg.tournament_k;
    search_cfg.winner_seeds = ga_cfg.winner_seeds;
    search_cfg.seed = ga_cfg.seed;
    search_cfg.stream = dataset_name + "_fold" + std::to_string(config.dataset.cv_fold);
    search_cfg.bounds = bounds;
    search_cfg.results_dir = config.dataset.results_dir;
    search_cfg.run_tag = config.experiment.run_tag + "_" + dataset_name + "_fold" +
                         std::to_string(config.dataset.cv_fold) + "_run" +
                         std::to_string(run_id + 1) + "_lstm";
    search_cfg.checkpoint_every_generations = ga_cfg.checkpoint_every_generations;
    search_cfg.config_hash = checkpoint_hash(cfg_hash, split);

    const auto ga_result = meeting01::ga::run_ga_search<meeting01::ga::LstmGaIndividual>(config,
        split,
        search_cfg,
        run_seed,
        [&](const meeting01::ga::LstmGaIndividual&)
        {
            nn::progress::ProgressManager::instance().update_bar(
                run_bar, static_cast<float>(++completed_runs));
        });

    const auto& winner = meeting01::ga::pick_winner(ga_result);

    nlohmann::json candidates_json;
    for (const auto& ind : ga_result.history)
        candidates_json.push_back({{"hidden_size", ind.genome.hidden_size},
            {"num_layers", ind.genome.num_layers},
            {"encoding", ind.genome.encoding},
            {"val_mse", ind.val_mse}});

    const nlohmann::json selected_hyperparams{
        {"hidden_size", winner.genome.hidden_size}, {"num_layers", winner.genome.num_layers}};

    const auto lstm_cfg = meeting01::ga::to_lstm_cfg(winner.genome, config, run_seed);
    nn::models::lstm::LSTMAutoencoder model(lstm_cfg);
    const ModelCost cost = frame_ae_cost(
        config, winner.genome.encoding, estimate_lstm_macs(lstm_cfg), lstm_ae_energy(lstm_cfg));

    finalize_baseline_selection(config,
        split,
        dataset_name,
        BaselineFamily{"lstm-ae", "lstm"},
        winner.genome.encoding,
        run_id,
        run_seed,
        backend_name,
        cfg_hash,
        models_dir,
        model,
        cost,
        selected_hyperparams,
        candidates_json,
        winner.val_mse,
        all_rows,
        pw_rows);

    return FamilyWinnerSummary{"lstm-ae", winner.val_mse, winner.inference_cost};
}

// GRU-AE analogue of run_lstm_ga_search — same RecurrentGenome axes, distinct type
// (GruGaIndividual) so evaluate_individual overload resolution trains the right cell
// (Meeting01RecurrentGaFitness.hpp).
FamilyWinnerSummary run_gru_ga_search(const Meeting01Config& config,
    const DatasetSplit& split,
    const std::string& dataset_name,
    int run_id,
    std::uint32_t run_seed,
    const std::string& backend_name,
    std::size_t cfg_hash,
    const std::filesystem::path& models_dir,
    std::uint32_t run_bar,
    int& completed_runs,
    std::vector<ResultRow>& all_rows,
    std::vector<PerWindowError>& pw_rows)
{
    const auto& ga_cfg = config.evaluation.ga.gru;

    meeting01::ga::RecurrentGenomeBounds bounds;
    bounds.min_hidden = ga_cfg.min_hidden;
    bounds.max_hidden = ga_cfg.max_hidden;
    bounds.min_layers = ga_cfg.min_layers;
    bounds.max_layers = ga_cfg.max_layers;
    // Floor hidden_size at latent_dim -- see run_lstm_ga_search's identical comment
    // (GRUAutoencoder has the same separate H->Z projection as LSTMAutoencoder).
    bounds.min_hidden = std::max(bounds.min_hidden, config.model.latent_dim);
    require_hidden_range(config, bounds.min_hidden, bounds.max_hidden, "gru");
    bounds.encoding_choices = recurrent_encoding_choices(config);

    meeting01::ga::GaSearchConfigT<meeting01::ga::RecurrentGenomeBounds> search_cfg;
    search_cfg.population_size = ga_cfg.population_size;
    search_cfg.generations = ga_cfg.generations;
    search_cfg.crossover_prob = ga_cfg.crossover_prob;
    search_cfg.mutation_prob = ga_cfg.mutation_prob;
    search_cfg.tournament_k = ga_cfg.tournament_k;
    search_cfg.winner_seeds = ga_cfg.winner_seeds;
    search_cfg.seed = ga_cfg.seed;
    search_cfg.stream = dataset_name + "_fold" + std::to_string(config.dataset.cv_fold);
    search_cfg.bounds = bounds;
    search_cfg.results_dir = config.dataset.results_dir;
    search_cfg.run_tag = config.experiment.run_tag + "_" + dataset_name + "_fold" +
                         std::to_string(config.dataset.cv_fold) + "_run" +
                         std::to_string(run_id + 1) + "_gru";
    search_cfg.checkpoint_every_generations = ga_cfg.checkpoint_every_generations;
    search_cfg.config_hash = checkpoint_hash(cfg_hash, split);

    const auto ga_result = meeting01::ga::run_ga_search<meeting01::ga::GruGaIndividual>(config,
        split,
        search_cfg,
        run_seed,
        [&](const meeting01::ga::GruGaIndividual&)
        {
            nn::progress::ProgressManager::instance().update_bar(
                run_bar, static_cast<float>(++completed_runs));
        });

    const auto& winner = meeting01::ga::pick_winner(ga_result);

    nlohmann::json candidates_json;
    for (const auto& ind : ga_result.history)
        candidates_json.push_back({{"hidden_size", ind.genome.hidden_size},
            {"num_layers", ind.genome.num_layers},
            {"encoding", ind.genome.encoding},
            {"val_mse", ind.val_mse}});

    const nlohmann::json selected_hyperparams{
        {"hidden_size", winner.genome.hidden_size}, {"num_layers", winner.genome.num_layers}};

    const auto gru_cfg = meeting01::ga::to_gru_cfg(winner.genome, config, run_seed);
    nn::models::gru::GRUAutoencoder model(gru_cfg);
    const ModelCost cost = frame_ae_cost(
        config, winner.genome.encoding, estimate_gru_macs(gru_cfg), gru_ae_energy(gru_cfg));

    finalize_baseline_selection(config,
        split,
        dataset_name,
        BaselineFamily{"gru-ae", "gru"},
        winner.genome.encoding,
        run_id,
        run_seed,
        backend_name,
        cfg_hash,
        models_dir,
        model,
        cost,
        selected_hyperparams,
        candidates_json,
        winner.val_mse,
        all_rows,
        pw_rows);

    return FamilyWinnerSummary{"gru-ae", winner.val_mse, winner.inference_cost};
}

// Transformer-AE analogue of run_lstm_ga_search. `n_heads` is drawn from
// bounds.head_choices and reconciled against d_model by repair_transformer
// (Meeting01TransformerGaGenome.cpp) — the one family whose genome carries a hard
// structural constraint (d_model % n_heads == 0).
FamilyWinnerSummary run_transformer_ga_search(const Meeting01Config& config,
    const DatasetSplit& split,
    const std::string& dataset_name,
    int run_id,
    std::uint32_t run_seed,
    const std::string& backend_name,
    std::size_t cfg_hash,
    const std::filesystem::path& models_dir,
    std::uint32_t run_bar,
    int& completed_runs,
    std::vector<ResultRow>& all_rows,
    std::vector<PerWindowError>& pw_rows)
{
    const auto& ga_cfg = config.evaluation.ga.transformer;

    meeting01::ga::TransformerGenomeBounds bounds;
    bounds.min_d_model = ga_cfg.min_d_model;
    bounds.max_d_model = ga_cfg.max_d_model;
    bounds.head_choices = ga_cfg.head_choices;
    bounds.min_layers = ga_cfg.min_layers;
    bounds.max_layers = ga_cfg.max_layers;
    bounds.min_d_ff = ga_cfg.min_d_ff;
    bounds.max_d_ff = ga_cfg.max_d_ff;
    // Floor d_model at latent_dim -- see run_lstm_ga_search's identical comment.
    // TransformerAutoencoder's to_latent_ is a separate d_model->Z Linear, so d_model <
    // latent_dim would make d_model (not latent_dim) that individual's real bottleneck.
    // repair_transformer's lo_k = ceil(min_d_model / n_heads) already keeps the repaired
    // d_model >= min_d_model for every legal n_heads, so raising the floor here is
    // sufficient -- no change needed in repair_transformer itself.
    bounds.min_d_model = std::max(bounds.min_d_model, config.model.latent_dim);
    bounds.encoding_choices = recurrent_encoding_choices(config);

    meeting01::ga::GaSearchConfigT<meeting01::ga::TransformerGenomeBounds> search_cfg;
    search_cfg.population_size = ga_cfg.population_size;
    search_cfg.generations = ga_cfg.generations;
    search_cfg.crossover_prob = ga_cfg.crossover_prob;
    search_cfg.mutation_prob = ga_cfg.mutation_prob;
    search_cfg.tournament_k = ga_cfg.tournament_k;
    search_cfg.winner_seeds = ga_cfg.winner_seeds;
    search_cfg.seed = ga_cfg.seed;
    search_cfg.stream = dataset_name + "_fold" + std::to_string(config.dataset.cv_fold);
    search_cfg.bounds = bounds;
    search_cfg.results_dir = config.dataset.results_dir;
    search_cfg.run_tag = config.experiment.run_tag + "_" + dataset_name + "_fold" +
                         std::to_string(config.dataset.cv_fold) + "_run" +
                         std::to_string(run_id + 1) + "_transformer";
    search_cfg.checkpoint_every_generations = ga_cfg.checkpoint_every_generations;
    search_cfg.config_hash = checkpoint_hash(cfg_hash, split);

    const auto ga_result =
        meeting01::ga::run_ga_search<meeting01::ga::TransformerGaIndividual>(config,
            split,
            search_cfg,
            run_seed,
            [&](const meeting01::ga::TransformerGaIndividual&)
            {
                nn::progress::ProgressManager::instance().update_bar(
                    run_bar, static_cast<float>(++completed_runs));
            });

    const auto& winner = meeting01::ga::pick_winner(ga_result);

    nlohmann::json candidates_json;
    for (const auto& ind : ga_result.history)
        candidates_json.push_back({{"d_model", ind.genome.d_model},
            {"n_heads", ind.genome.n_heads},
            {"n_layers", ind.genome.n_layers},
            {"d_ff", ind.genome.d_ff},
            {"encoding", ind.genome.encoding},
            {"val_mse", ind.val_mse}});

    const nlohmann::json selected_hyperparams{{"d_model", winner.genome.d_model},
        {"n_heads", winner.genome.n_heads},
        {"n_layers", winner.genome.n_layers},
        {"d_ff", winner.genome.d_ff}};

    const auto tf_cfg = meeting01::ga::to_transformer_cfg(winner.genome, config, run_seed);
    nn::models::transformer::TransformerAutoencoder model(tf_cfg);
    const ModelCost cost = frame_ae_cost(config,
        winner.genome.encoding,
        estimate_transformer_macs(tf_cfg),
        transformer_ae_energy(tf_cfg));

    finalize_baseline_selection(config,
        split,
        dataset_name,
        BaselineFamily{"transformer-ae", "transformer"},
        winner.genome.encoding,
        run_id,
        run_seed,
        backend_name,
        cfg_hash,
        models_dir,
        model,
        cost,
        selected_hyperparams,
        candidates_json,
        winner.val_mse,
        all_rows,
        pw_rows);

    return FamilyWinnerSummary{"transformer-ae", winner.val_mse, winner.inference_cost};
}

// Hard leakage gate + split manifest. Aborts the run (named exception, no fallback) if
// any speaker or any source recording appears in more than one of train/val/test. The
// manifest is also the fold's provenance record: its results_format is what the
// post-processing scripts check before they use any of the fold's numbers.
void assert_split_disjoint_and_manifest(
    const Meeting01Config& config, const DatasetSplit& split, const std::string& dataset_name)
{
    // cv_fold is always >= 0 post-validate() (the pooled/shuffled legacy split was
    // removed 2026-09-23); this guard is now unreachable dead code, kept only so a
    // future caller that somehow bypasses validate() still fails safe by skipping
    // the assertion rather than crashing on an unset fold.
    if (config.dataset.cv_fold < 0) return;

    auto speakers = [](const std::vector<WindowMetadata>& m)
    {
        std::set<std::string> s;
        for (const auto& w : m) s.insert(w.speaker);
        return s;
    };
    auto recordings = [](const std::vector<WindowMetadata>& m)
    {
        std::set<int> s;
        for (const auto& w : m) s.insert(w.recording_id);
        return s;
    };

    const std::array<std::pair<std::string, const std::vector<WindowMetadata>*>, 3> parts{
        {{"train", &split.train_meta}, {"val", &split.val_meta}, {"test", &split.test_meta}}};

    for (std::size_t i = 0; i < parts.size(); ++i)
        for (std::size_t k = i + 1; k < parts.size(); ++k)
        {
            const auto si = speakers(*parts[i].second);
            const auto sk = speakers(*parts[k].second);
            for (const auto& sp : si)
                if (sk.count(sp) != 0)
                    throw std::runtime_error("LEAKAGE: speaker '" + sp + "' in both " +
                                             parts[i].first + " and " + parts[k].first + " (fold " +
                                             std::to_string(config.dataset.cv_fold) + ")");
            const auto ri = recordings(*parts[i].second);
            const auto rk = recordings(*parts[k].second);
            for (int rid : ri)
                if (rk.count(rid) != 0)
                    throw std::runtime_error("LEAKAGE: recording " + std::to_string(rid) +
                                             " in both " + parts[i].first + " and " +
                                             parts[k].first + " (fold " +
                                             std::to_string(config.dataset.cv_fold) + ")");
        }

    if (config.dataset.results_dir.empty()) return;
    nlohmann::json man;
    man["dataset"] = dataset_name;
    man["cv_fold"] = config.dataset.cv_fold;
    man["cv_num_folds"] = config.dataset.cv_num_folds;
    man["seed"] = config.experiment.seed;
    // The run's own record of the two numbers the PCA / mean-frame references must match
    // (03_meeting01_pca_mean_baselines.py checks them against the profile it is given): the
    // bottleneck every family of this dataset was built with -- PCA's k -- and the window
    // width. 0 for latent_dim means the profile set no width and each family derived its
    // own from encoder_layer_spec, which leaves PCA no single k; 03_ refuses that case.
    man["latent_dim"] = config.model.latent_dim;
    man["window_size"] = config.dataset.resolve(dataset_name).window_size;
    // What ran, in full: 02_ writes the paper's configuration numbers from these two records
    // (and refuses folds that disagree), so the text cannot drift from the run.
    man["config"] = resolved_config_json(config);
    man["source"] = dataset_source_json(config.dataset.resolve(dataset_name));
    const std::set<std::string> train_speakers = speakers(split.train_meta);
    man["speakers"]["train"] =
        std::vector<std::string>(train_speakers.begin(), train_speakers.end());
    man["speakers"]["val"] = split.val_speaker;
    man["speakers"]["test"] = split.test_speaker;
    man["window_counts"] = {{"train", split.train_samples.size()},
        {"val", split.val_samples.size()},
        {"test", split.test_samples.size()}};
    auto rec_list = [&](const std::vector<WindowMetadata>& m)
    {
        std::map<int, int> counts;
        for (const auto& w : m) ++counts[w.recording_id];
        nlohmann::json arr = nlohmann::json::array();
        for (const auto& [rid, c] : counts)
            arr.push_back({{"recording_id", rid}, {"window_count", c}});
        return arr;
    };
    man["recordings"]["train"] = rec_list(split.train_meta);
    man["recordings"]["val"] = rec_list(split.val_meta);
    man["recordings"]["test"] = rec_list(split.test_meta);
    man["composition"]["train"] = split_composition_json(split.train_meta);
    man["composition"]["val"] = split_composition_json(split.val_meta);
    man["composition"]["test"] = split_composition_json(split.test_meta);

    const std::filesystem::path man_path =
        std::filesystem::path(config.dataset.results_dir) /
        (fold_output_tag(config, dataset_name) + "_split_manifest.json");
    write_fold_manifest(man_path, std::move(man));
}

// Writes this fold's PCA / mean-frame reference inputs (write_reference_inputs: the
// target window of every train/val/test window + valid_length) next to the other fold
// outputs. Until 2026-10-06 this dumped encode_sample(window) once per encoding instead,
// so under poisson/latency the references were fitted and scored on 0/1 spike trains, a
// target no trained family reconstructs (they all reconstruct the analog window).
void dump_reference_inputs(
    const Meeting01Config& config, const DatasetSplit& split, const std::string& dataset_name)
{
    if (config.dataset.results_dir.empty()) return;
    const std::filesystem::path dir(config.dataset.results_dir);
    std::filesystem::create_directories(dir);
    write_reference_inputs(dir, fold_output_tag(config, dataset_name), split);
    NN_LOG_INFO(
        "[loso] reference-baseline inputs written: " + std::to_string(split.train_samples.size()) +
        " train + " + std::to_string(split.val_samples.size()) + " val + " +
        std::to_string(split.test_samples.size()) + " test target windows");
}

// Per-dataset bottleneck width (2026-09-23): a signal domain sizes its own hole (short
// audio tolerates a much harder squeeze than EEG before reconstruction degrades -- see
// .wiki/Experiments/Meeting01.md's "latent_dim is fixed, not evolved" section for the
// literature). Returns a copy of `config` with the override applied, so callers read
// the result instead of `config` (a same-named shadow would do this for free but trips
// -Wshadow, which this project fixes rather than suppresses). Only overrides
// model.latent_dim when this dataset actually configured one (Dataset- or
// DatasetSource-level > 0); profiles with no such override keep their single global
// model.latent_dim untouched.
auto resolve_dataset_config(const Meeting01Config& config, const std::string& dataset_name)
    -> Meeting01Config
{
    Meeting01Config resolved_config = config;
    if (const int resolved_latent = config.dataset.resolve(dataset_name).latent_dim;
        resolved_latent > 0)
    {
        resolved_config.model.latent_dim = resolved_latent;
    }
    return resolved_config;
}

// The SNN-AE manifest a finished run of this fold left (its name carries the winning encoding).
auto read_snn_manifest(const Meeting01Config& config, const std::string& dataset_name, int run_id)
    -> nlohmann::json
{
    const std::filesystem::path dir(config.dataset.results_dir);
    std::vector<std::filesystem::path> found;
    for (const auto& encoding : config.evaluation.encodings)
    {
        const auto path = dir / (fold_output_tag(config, dataset_name) + "_" + encoding + "_run" +
                                    std::to_string(run_id + 1) + "_model_selection_manifest.json");
        if (std::filesystem::exists(path)) found.push_back(path);
    }
    if (found.size() != 1)
        throw std::runtime_error(
            "--validate-selected: " + std::to_string(found.size()) + " SNN-AE manifests for " +
            fold_output_tag(config, dataset_name) + " run " + std::to_string(run_id + 1) + " in " +
            dir.string() + ", expected 1. Finish the fold (or fetch it) before measuring it.");
    std::ifstream in(found.front());
    auto manifest = nlohmann::json::parse(in);
    if (manifest.at("results_format").get<int>() != kResultsFormat)
        throw std::runtime_error("--validate-selected: " + found.front().string() +
                                 " has another results_format; run the fold again.");
    return manifest;
}

// Measures, on the VALIDATION block, the two networks each finished run of a fold selected: the
// SNN-AE winner and its ann-ae control, trained on the training block only, on the same fresh
// seeds rescore_front used. Why: the window length is chosen by the mean of the two networks'
// validation errors (12_meeting01_window_choice.py), and a run records that error for the SNN-AE
// alone, because the control is not searched. The SNN-AE is measured again as a check: it must
// give back the value of its manifest. The test block is not read.
void validate_selected(const Meeting01Config& config, const std::filesystem::path& out_dir)
{
    const auto& ga_cfg = config.evaluation.ga.snn;
    if (ga_cfg.winner_seeds < 2)
        throw std::invalid_argument(
            "--validate-selected: evaluation.ga.snn.winner_seeds must be >= 2; with 1 the "
            "manifest's "
            "val_mse is the search's own score, which these seeds do not reproduce.");
    std::filesystem::create_directories(out_dir);
    for (const auto& dataset_name : config.evaluation.datasets)
    {
        const Meeting01Config resolved = resolve_dataset_config(config, dataset_name);
        Meeting01Config ann_config = resolved;
        ann_config.model.lstm_frame_size = resolved.dataset.window_size;
        ann_config.model.recurrent_time_steps = 1;
        const DatasetSplit split = build_split(resolved, dataset_name, resolved.dataset.cv_fold);

        nlohmann::json out{{"dataset", dataset_name},
            {"cv_fold", resolved.dataset.cv_fold},
            {"window_size", resolved.dataset.window_size},
            {"latent_dim", resolved.model.latent_dim},
            {"results_format", kResultsFormat},
            {"trained_on", split.train_speakers},
            {"measured_on", split.val_speaker},
            {"runs", nlohmann::json::array()}};
        for (int run_id = 0; run_id < resolved.experiment.repeats; ++run_id)
        {
            const auto manifest = read_snn_manifest(resolved, dataset_name, run_id);
            const auto& selected = manifest.at("selected");
            const auto run_seed = manifest.at("seed").get<std::uint32_t>();
            meeting01::ga::Meeting01GaIndividual snn;
            snn.genome.architecture = selected.at("architecture").get<std::string>();
            snn.genome.encoding = selected.at("encoding").get<std::string>();
            snn.genome.encoder_widths = selected.at("encoder_widths").get<std::vector<int>>();
            snn.genome.voltage_threshold = selected.at("v_th").get<float>();
            snn.genome.alpha = selected.at("alpha").get<float>();
            snn.genome.time_steps = selected.at("time_steps").get<int>();

            nlohmann::json snn_scores = nlohmann::json::array();
            nlohmann::json ann_scores = nlohmann::json::array();
            for (int extra = 1; extra <= ga_cfg.winner_seeds; ++extra)
            {
                const std::uint32_t seed = run_seed + static_cast<std::uint32_t>(extra) * 7919U;
                evaluate_individual(snn, resolved, split, seed, 0, 0);
                snn_scores.push_back(snn.val_mse);

                ProtocolAutoencoder ann(
                    make_ann_twin_cfg(resolved, snn.genome.encoder_widths, seed));
                float train_ms = 0.0F;
                float infer_ms = 0.0F;
                const TrainResult trained = train_ae(ann,
                    ann_config,
                    split.train_samples,
                    split.val_samples,
                    split.train_meta,
                    split.val_meta,
                    "direct",
                    seed,
                    0,
                    0,
                    "ann-ae validation",
                    "ann-ae (validation)",
                    ModelCost{},
                    train_ms,
                    infer_ms);
                ann_scores.push_back(trained.metrics.mse);
            }
            out["runs"].push_back({{"run_id", run_id + 1},
                {"seed", run_seed},
                {"encoder_widths", snn.genome.encoder_widths},
                {"recorded_snn_val_mse", selected.at("val_mse")},
                {"snn_val_mse", snn_scores},
                {"ann_val_mse", ann_scores}});
        }
        const auto path =
            out_dir / (fold_output_tag(resolved, dataset_name) + "_validation_scores.json");
        std::ofstream file(path);
        file << out.dump(1) << '\n';
        if (!file)
            throw std::runtime_error("--validate-selected: could not write " + path.string());
        NN_LOG_INFO("[validate-selected] " + path.string());
    }
}

// Writes every result artifact for the whole experiment: comparative CSV, publication
// table, JSON summary, and (when configured) the pgfplots/LaTeX exports.
void write_experiment_outputs(const Meeting01Config& config,
    std::size_t cfg_hash,
    const std::vector<ResultRow>& all_rows,
    const std::filesystem::path& out_dir)
{
    // Under nested LOSO each (dataset, fold) runs as its own process (one
    // `--dataset` + one `--cv-fold`); tag every output with dataset + fold so the
    // runs do not clobber each other. The Python aggregator globs
    // `<run_tag>_<dataset>_fold*_comparative_metrics.csv`.
    const std::string tag = fold_output_tag(config,
        config.evaluation.datasets.empty() ? std::string{} : config.evaluation.datasets.front());

    const std::filesystem::path table_path = out_dir / (tag + "_publication_table.csv");
    write_publication_table(table_path, all_rows);

    const std::filesystem::path summary_json = out_dir / (tag + "_summary.json");
    write_summary_json(summary_json, config, cfg_hash, all_rows);

    // LAST, after every other output of the fold: 01_meeting01_run_loso.sh's RESUME=1 skips a
    // fold as soon as this file exists, so a process killed between two of the writes above
    // must find it absent and rerun the fold, not skip one with half its outputs. It used to
    // be written first. (Atomic on its own -- see write_rows_csv.)
    const std::filesystem::path csv_path = out_dir / (tag + "_comparative_metrics.csv");
    write_rows_csv(csv_path, all_rows);

    NN_LOG_INFO("[comparative] Results written to: " + csv_path.string() + ", " +
                table_path.string() + ", " + summary_json.string());
}

} // namespace

auto run_comparative_experiment(int argc, char* argv[]) -> int
{
    using namespace meeting01;

    try
    {
        const CliOptions cli = parse_cli(argc, argv);
        if (cli.help)
        {
            print_usage(argv[0]);
            return 0;
        }
        if (cli.no_tui) nn::progress::ProgressManager::instance().set_enabled(false);

        const Meeting01Config config = load_config(resolve_profile_path(cli), cli);
        config.validate();
        if (cli.print_resolved_config)
        {
            nlohmann::json out;
            out["config"] = resolved_config_json(config);
            out["results_format"] = kResultsFormat;
            for (const auto& name : config.evaluation.datasets)
            {
                out["datasets"][name]["source"] = dataset_source_json(config.dataset.resolve(name));
                out["datasets"][name]["latent_dim"] =
                    resolve_dataset_config(config, name).model.latent_dim;
            }
            std::cout << out.dump(2) << '\n';
            return 0;
        }
        if (cli.repeat > config.experiment.repeats)
            throw std::invalid_argument(
                "--repeat " + std::to_string(cli.repeat) + ": the profile has only " +
                std::to_string(config.experiment.repeats) + " repetitions.");
        if (cli.repeat > 0 && config.experiment.check_determinism)
            throw std::invalid_argument(
                "--repeat: experiment.check_determinism compares the repetitions with one another, "
                "so it needs all of them in one run.");
        if (cli.repeat > 0 && !cli.validate_selected_dir.empty())
            throw std::invalid_argument(
                "--repeat: --validate-selected measures every repetition of a finished fold; "
                "leave one of the two options out.");
        // The repetitions this process runs: all of them, or only the one asked for.
        const int first_run = cli.repeat > 0 ? cli.repeat - 1 : 0;
        const int end_run = cli.repeat > 0 ? cli.repeat : config.experiment.repeats;
        if (!cli.validate_selected_dir.empty())
        {
            validate_selected(config, cli.validate_selected_dir);
            return 0;
        }
        const std::size_t cfg_hash = config_hash(config);
        const std::string backend_name = active_backend_name();

        const OutputDirs dirs = resolve_output_dirs(config);
        const std::filesystem::path& out_dir = dirs.out_dir;
        const std::filesystem::path& models_dir = dirs.models_dir;

        std::vector<ResultRow> all_rows;

        // Total individual runs: every searched family (SNN and, since the 2026-09-22
        // scope change, every baseline too) is its own GA search of
        // population×(1+generations) evaluations per (dataset, repeat) — encoding is a
        // gene for all four families now, not an outer sweep dimension for any of them,
        // so it does not multiply any family's cost.
        const int n_datasets = static_cast<int>(config.evaluation.datasets.size());
        const auto& gc = config.evaluation.ga;
        auto ga_evals = [](int population, int generations)
        { return population * (1 + generations); };
        int evals_per_dataset_repeat = 0;
        if (!config.evaluation.snn_architectures.empty())
            evals_per_dataset_repeat += ga_evals(gc.snn.population_size, gc.snn.generations);
        for (const auto& family : config.evaluation.baselines)
        {
            if (family == "lstm-ae")
                evals_per_dataset_repeat += ga_evals(gc.lstm.population_size, gc.lstm.generations);
            else if (family == "gru-ae")
                evals_per_dataset_repeat += ga_evals(gc.gru.population_size, gc.gru.generations);
            else if (family == "transformer-ae")
                evals_per_dataset_repeat +=
                    ga_evals(gc.transformer.population_size, gc.transformer.generations);
        }
        const int total_outer_runs = n_datasets * (end_run - first_run) * evals_per_dataset_repeat;

        const uint32_t run_bar = nn::progress::ProgressManager::instance().create_bar(
            "Profile: " + config.experiment.run_tag, static_cast<float>(total_outer_runs));
        nn::progress::ProgressManager::instance().set_description(
            run_bar, "SNN vs LSTM comparative experiment");

        int completed_runs = 0;

        // Structured JSONL event sink for the live monitor. One file per (dataset, fold)
        // process, truncated on open. Disabled for the legacy pooled path or when no
        // results_dir is set — every emit() then no-ops.
        if (config.dataset.cv_fold >= 0 && !config.dataset.results_dir.empty() &&
            !config.evaluation.datasets.empty())
        {
            const std::string& ev_ds = config.evaluation.datasets.front();
            ExperimentEvents::instance().open((std::filesystem::path(config.dataset.results_dir) /
                                               (fold_output_tag(config, ev_ds) + "_events.jsonl"))
                    .string());
            ExperimentEvents::instance().set_common({{"v", 1},
                {"run_tag", config.experiment.run_tag},
                {"dataset", ev_ds},
                {"fold", config.dataset.cv_fold}});
            const char* git_env = std::getenv("MEETING01_GIT_COMMIT");
            ExperimentEvents::instance().emit("session_begin",
                {{"cv_num_folds", config.dataset.cv_num_folds},
                    {"all_datasets", config.evaluation.datasets},
                    {"seed", config.experiment.seed},
                    {"repeats", config.experiment.repeats},
                    {"total_outer_runs", total_outer_runs},
                    {"config_hash", cfg_hash},
                    {"git_commit",
                        (git_env != nullptr && git_env[0] != '\0') ? git_env : "unknown"},
                    {"backend", backend_name},
                    {"caps",
                        {{"train", config.dataset.loso_max_train_windows},
                            {"val", config.dataset.loso_max_val_windows},
                            {"test", config.dataset.loso_max_test_windows}}},
                    {"search_space",
                        {{"snn_architectures", config.evaluation.snn_architectures},
                            {"encodings", config.evaluation.encodings},
                            {"baselines", config.evaluation.baselines},
                            {"ga",
                                {{"snn",
                                     {{"population_size", config.evaluation.ga.snn.population_size},
                                         {"generations", config.evaluation.ga.snn.generations},
                                         {"voltage_threshold_range",
                                             {config.evaluation.ga.snn.voltage_threshold_min,
                                                 config.evaluation.ga.snn.voltage_threshold_max}},
                                         {"alpha_range",
                                             {config.evaluation.ga.snn.alpha_min,
                                                 config.evaluation.ga.snn.alpha_max}}}},
                                    {"lstm",
                                        {{"population_size",
                                             config.evaluation.ga.lstm.population_size},
                                            {"generations",
                                                config.evaluation.ga.lstm.generations}}},
                                    {"gru",
                                        {{"population_size",
                                             config.evaluation.ga.gru.population_size},
                                            {"generations", config.evaluation.ga.gru.generations}}},
                                    {"transformer",
                                        {{"population_size",
                                             config.evaluation.ga.transformer.population_size},
                                            {"generations",
                                                config.evaluation.ga.transformer
                                                    .generations}}}}}}}});
        }

        for (const auto& dataset_name : config.evaluation.datasets)
        {
            // The rest of the loop body reads `resolved_config` (per-dataset latent_dim
            // applied), not `config` -- see resolve_dataset_config.
            const Meeting01Config resolved_config = resolve_dataset_config(config, dataset_name);

            NN_LOG_INFO("[loso] " + dataset_name + " fold" +
                        std::to_string(resolved_config.dataset.cv_fold) + ": building split…");
            const auto t_bs0 = std::chrono::steady_clock::now();
            const DatasetSplit split =
                build_split(resolved_config, dataset_name, resolved_config.dataset.cv_fold);
            NN_LOG_INFO("[loso] split built: train=" + std::to_string(split.train_samples.size()) +
                        " val=" + std::to_string(split.val_samples.size()) +
                        " test=" + std::to_string(split.test_samples.size()) + "  (" +
                        std::to_string(std::chrono::duration_cast<std::chrono::milliseconds>(
                            std::chrono::steady_clock::now() - t_bs0)
                                .count()) +
                        " ms)");
            assert_split_disjoint_and_manifest(resolved_config, split, dataset_name);
            NN_LOG_INFO("[loso] leakage gate + split manifest OK");

            ExperimentEvents::instance().emit("fold_begin",
                {{"dataset", dataset_name},
                    {"window_counts",
                        {{"train", split.train_samples.size()},
                            {"val", split.val_samples.size()},
                            {"test", split.test_samples.size()}}},
                    {"speakers",
                        {{"train", split.train_speakers},
                            {"val", split.val_speaker},
                            {"test", split.test_speaker}}}});

            // Per-window reconstruction errors accumulate across every model / encoding /
            // seed of this fold, then flush once. Rows coming straight from a resume
            // checkpoint are not regenerated — clear results/meeting01/checkpoints/ before
            // a run that needs the per-window CSV (the article pipeline always does).
            std::vector<PerWindowError> pw_rows;

            // Inputs of the PCA / mean-frame references (fitted afterwards, outside this
            // binary, by 03_meeting01_pca_mean_baselines.py) -- not part of any fit here.
            // Written at fold start, before any training, and once per fold: the target
            // window does not depend on the encoding.
            dump_reference_inputs(resolved_config, split, dataset_name);

            // Architecture search: every family (SNN and, since the 2026-09-22 scope
            // change, every baseline too) runs its own NSGA-II search once per
            // (dataset, run_id), covering every encoding and architecture axis jointly
            // — encoding is a gene for all four families now, not an outer sweep
            // dimension for any of them, so there is no per-encoding loop left here.
            //
            // A repetition takes nothing from the one before: every generator is created inside
            // it, from run_seed, and the split above is only read. So `--repeat k` gives the
            // numbers repetition k has in the whole run. Keep it so.
            for (int run_id = first_run; run_id < end_run; ++run_id)
            {
                const std::uint32_t run_seed =
                    resolved_config.experiment.seed_deterministic
                        ? resolved_config.experiment.seed
                        : resolved_config.experiment.seed + static_cast<std::uint32_t>(run_id);

                std::vector<FamilyWinnerSummary> family_winners;

                for (const auto& family : resolved_config.evaluation.baselines)
                {
                    if (family == "lstm-ae")
                    {
                        family_winners.push_back(run_lstm_ga_search(resolved_config,
                            split,
                            dataset_name,
                            run_id,
                            run_seed,
                            backend_name,
                            cfg_hash,
                            models_dir,
                            run_bar,
                            completed_runs,
                            all_rows,
                            pw_rows));
                    }
                    else if (family == "gru-ae")
                    {
                        family_winners.push_back(run_gru_ga_search(resolved_config,
                            split,
                            dataset_name,
                            run_id,
                            run_seed,
                            backend_name,
                            cfg_hash,
                            models_dir,
                            run_bar,
                            completed_runs,
                            all_rows,
                            pw_rows));
                    }
                    else if (family == "transformer-ae")
                    {
                        family_winners.push_back(run_transformer_ga_search(resolved_config,
                            split,
                            dataset_name,
                            run_id,
                            run_seed,
                            backend_name,
                            cfg_hash,
                            models_dir,
                            run_bar,
                            completed_runs,
                            all_rows,
                            pw_rows));
                    }
                    else if (family == "ann-ae")
                    {
                        // Not searched: runs after the SNN search below, from its winner.
                    }
                    else
                    {
                        throw std::invalid_argument(
                            "run_comparative_experiment: unknown baseline '" + family +
                            "' — validate() should have rejected this. Valid: lstm-ae, "
                            "gru-ae, transformer-ae, ann-ae.");
                    }
                }

                if (!resolved_config.evaluation.snn_architectures.empty())
                {
                    family_winners.push_back(run_snn_ga_search(resolved_config,
                        split,
                        dataset_name,
                        run_id,
                        run_seed,
                        backend_name,
                        cfg_hash,
                        models_dir,
                        run_bar,
                        completed_runs,
                        all_rows,
                        pw_rows));
                }

                // The matched ANN control. Not part of the winner comparison below: it is a
                // control, not a searched candidate.
                const auto ann_it = std::find(resolved_config.evaluation.baselines.begin(),
                    resolved_config.evaluation.baselines.end(),
                    "ann-ae");
                if (ann_it != resolved_config.evaluation.baselines.end())
                {
                    const auto snn_it = std::find_if(family_winners.begin(),
                        family_winners.end(),
                        [](const FamilyWinnerSummary& w) { return w.family_token == "snn-ae"; });
                    if (snn_it == family_winners.end())
                        throw std::logic_error(
                            "run_comparative_experiment: 'ann-ae' is in evaluation.baselines "
                            "but the SNN search produced no winner -- validate() requires an "
                            "SNN architecture for it.");
                    run_ann_twin(resolved_config,
                        split,
                        dataset_name,
                        run_id,
                        run_seed,
                        backend_name,
                        cfg_hash,
                        models_dir,
                        *snn_it,
                        all_rows,
                        pw_rows);
                }

                // Compare the 4 winners: same ordering pick_winner already uses within a
                // single family's Pareto front (val_mse first, inference_cost the tie-
                // break). This is the "find the best autoencoder, period" step the
                // 2026-09-22 scope change is actually for — the per-family manifests
                // each finalize_*_selection call already wrote only answer "what won
                // within this family".
                if (!family_winners.empty() && !resolved_config.dataset.results_dir.empty())
                {
                    const auto overall = std::min_element(family_winners.begin(),
                        family_winners.end(),
                        [](const FamilyWinnerSummary& a, const FamilyWinnerSummary& b)
                        {
                            if (a.val_mse != b.val_mse) return a.val_mse < b.val_mse;
                            return a.inference_cost < b.inference_cost;
                        });

                    nlohmann::json man;
                    man["dataset"] = dataset_name;
                    man["cv_fold"] = resolved_config.dataset.cv_fold;
                    man["run_id"] = run_id + 1;
                    man["seed"] = run_seed;
                    man["selection_metric"] = "val_mse";
                    man["overall_winner"] = overall->family_token;
                    for (const auto& fw : family_winners)
                        man["families"].push_back({{"family", fw.family_token},
                            {"val_mse", fw.val_mse},
                            {"inference_cost", fw.inference_cost}});
                    const std::filesystem::path man_path =
                        std::filesystem::path(resolved_config.dataset.results_dir) /
                        (fold_output_tag(resolved_config, dataset_name) + "_run" +
                            std::to_string(run_id + 1) + "_overall_winner_manifest.json");
                    write_fold_manifest(man_path, std::move(man));
                }
            }

            if (!pw_rows.empty() && !resolved_config.dataset.results_dir.empty())
            {
                const std::filesystem::path pw_path =
                    std::filesystem::path(resolved_config.dataset.results_dir) /
                    (fold_output_tag(resolved_config, dataset_name) + "_per_window_errors.csv");
                write_per_window_errors_csv(pw_path, pw_rows);
            }

            // Re-attach to the on-disk file by path before the terminal event:
            // an external process (e.g. a `git` working-tree op on a tracked
            // events file) may have swapped the inode mid-run, leaving our fd
            // pointed at an unlinked orphan.
            ExperimentEvents::instance().reopen_append();
            ExperimentEvents::instance().emit(
                "fold_end", {{"dataset", dataset_name}, {"pw_rows", pw_rows.size()}});
        }

        ExperimentEvents::instance().reopen_append();
        ExperimentEvents::instance().emit(
            "session_end", {{"status", "ok"}, {"n_rows", all_rows.size()}});
        ExperimentEvents::instance().close();

        nn::progress::ProgressManager::instance().complete_bar(run_bar);
        nn::progress::ProgressManager::instance().shutdown();

        if (config.experiment.repeats > 1 && config.experiment.check_determinism)
        {
            validate_repeat_determinism(config, all_rows);
        }

        write_experiment_outputs(config, cfg_hash, all_rows, out_dir);

        flushProgressAsync();
        return 0;
    }
    catch (const std::exception& ex)
    {
        NN_LOG_ERROR(std::string("[comparative] Fatal error: ") + ex.what());
        ExperimentEvents::instance().reopen_append();
        ExperimentEvents::instance().emit("session_error", {{"what", ex.what()}});
        ExperimentEvents::instance().close();
        return 1;
    }
}

} // namespace meeting01
