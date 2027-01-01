/**
 * @file src/experiments/thesis/thesis.cpp
 * @brief Experiment05 entry point: biometric authentication of severely dysphonic speakers.
 *
 * Usage:
 *   thesis --config <profile.json> [--repeat <k>]
 *
 * --repeat k runs only repetition k, exactly as the full run would (seed, output names); the
 * GridUnesp array runs Phase 01 as one such process per (profile, repetition). ThesisCli.hpp.
 */

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <iostream>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "ThesisParameters.hpp"
#include "lib/include/DegradeVoices.hpp"
#include "lib/include/DegradedVoiceCache.hpp"
#include "lib/include/FeatureDiskCache.hpp"
#include "lib/include/FoldCheckpoint.hpp"
#include "lib/include/ParaconsistentSubsets.hpp"
#include "lib/include/ThesisClassifiers.hpp"
#include "lib/include/ThesisCli.hpp"
#include "lib/include/ThesisConfig.hpp"
#include "lib/include/ThesisDataset.hpp"
#include "lib/include/ThesisFeatureExtraction.hpp"
#include "lib/include/ThesisOutput.hpp"
#include "lib/include/ThesisParaconsistent.hpp"
#include "lib/include/ThesisPerFold.hpp"
#include "progress/ProgressManager.hpp"
#include "statistics/GenuineImpostorEERScorer.hpp"
#include "utility/progress.hpp"

namespace
{
// Provenance/determinism fingerprint of the run: a hash of every declared key (the
// Meeting01 config_hash analog). ThesisConfig refuses undeclared keys the run reads and
// declared keys it ignores, so the declared keys are exactly the run's configuration —
// two runs with the same hash trained the same model on the same pipeline with the same
// seed, and a key that changes nothing cannot change the hash.
std::size_t config_fingerprint(const thesis::ThesisConfig& cfg)
{
    return std::hash<std::string>{}(cfg.declared_json().dump());
}

// Every artefact of one repetition. Ranking artefacts are always written (empty under the
// per-fold protocol, which ranks inside each fold); classifier artefacts when it ran.
void write_outputs(const thesis::ThesisConfig& cfg,
    const thesis::ThesisDatasetView& view,
    const std::vector<thesis::ClassificationResult>& results,
    const std::vector<thesis::ParaconsistentScore>& scores)
{
    auto& pm = nn::progress::ProgressManager::instance();
    const std::string& results_dir = cfg.dataset.results_dir;
    const std::string& tag = cfg.experiment.run_tag;

    // Ranking artefacts are always written; classifier artefacts only when it ran.
    thesis::write_paraconsistent_csv(results_dir, tag, scores);
    thesis::write_summary_json(results_dir,
        tag,
        cfg,
        results,
        scores,
        view.n_subjects,
        view.n_stimuli,
        view.samples.size(),
        config_fingerprint(cfg));
    if (cfg.classifier.enabled)
    {
        thesis::write_metrics_csv(results_dir, tag, results);
        thesis::write_comparison_dat(results_dir, tag, results);
        thesis::write_learning_curves_dat(
            results_dir, tag, results); // Meeting01 epoch-history analog
    }

    for (const auto& r : results)
    {
        std::ostringstream oss;
        oss << "[Thesis] " << r.feature_set_label << "  acc=" << r.mean_accuracy << " ±"
            << r.std_accuracy << "  EER=" << r.mean_eer << "  spec=" << r.mean_specificity;
        pm.log(oss.str());
    }
    pm.log("[Thesis] Done. Results written to " + results_dir);
}

// Run one full pipeline iteration with the given config (seed + run_tag already set).
// `view` is loaded once by the caller — dataset loading is seed-independent, so
// repeats share it. `cached_features` is non-null when feature extraction is also
// seed-independent (handcrafted strategy); AE strategies pass null and re-extract
// per repeat because AE training depends on the repeat's seed.
// Verification protocol: per test speaker, the first utterance is the enrolment
// template and the rest are probes scored against every template (cosine).
constexpr std::size_t kEnrolUtterancesPerSpeaker =
    static_cast<std::size_t>(thesis::params::kEnrolUtterancesPerSpeaker);

void run_once(const thesis::ThesisConfig& cfg,
    const thesis::ThesisDatasetView& view,
    const std::vector<thesis::FeatureSet>* cached_features,
    const std::vector<thesis::FeatureSet>* degraded_features)
{
    auto& pm = nn::progress::ProgressManager::instance();

    // ── 3. Feature extraction ────────────────────────────────────────────────
    std::vector<thesis::FeatureSet> extracted;
    if (cached_features == nullptr)
    {
        extracted = thesis::extract_features(view, cfg, /*on_model_trained=*/nullptr);
    }
    const auto& feature_sets = (cached_features != nullptr) ? *cached_features : extracted;
    pm.log("[Thesis] Extracted " + std::to_string(feature_sets.size()) + " feature set(s).");

    // ── 4. Paraconsistent ranking ────────────────────────────────────────────
    std::vector<thesis::ParaconsistentScore> scores;
    if (cfg.paraconsistent.enabled)
    {
        scores = thesis::rank_feature_sets(view.samples, feature_sets);
        pm.log("[Thesis] Paraconsistent ranking:");
        for (const auto& s : scores)
        {
            std::ostringstream oss;
            oss << "  " << s.label << " alpha=" << s.alpha << " beta=" << s.beta
                << " D_truth=" << s.d_truth;
            pm.log(oss.str());
        }
        if (cfg.paraconsistent.speaker_subsets)
            thesis::write_subsets_csv(cfg.dataset.results_dir,
                cfg.experiment.run_tag,
                thesis::score_speaker_subsets(view.samples,
                    feature_sets,
                    cfg.paraconsistent.fold_k,
                    cfg.paraconsistent.fold_seed,
                    cfg.paraconsistent.fold_repeats));
    }

    // ── 5. Classification (Phase 01 only) ────────────────────────────────────
    // When classifier.enabled is false, this is a Phase 00 run: stop after
    // paraconsistent ranking and emit only the ranking artefacts.
    std::vector<thesis::ClassificationResult> results;
    if (cfg.classifier.enabled)
    {
        const int total_outer_folds = static_cast<int>(feature_sets.size()) * cfg.training.k_folds;
        const uint32_t global_bar = pm.create_bar(
            "Thesis | " + cfg.experiment.run_tag, static_cast<float>(total_outer_folds));
        pm.set_description(global_bar,
            cfg.classifier.type + " | " + cfg.classifier.text_mode + " | " +
                std::to_string(cfg.training.k_folds) + "-fold CV");

        const statistics::GenuineImpostorEERScorer scorer(kEnrolUtterancesPerSpeaker);
        if (degraded_features != nullptr && degraded_features->size() != feature_sets.size())
            throw std::logic_error("thesis: degraded and clean feature sets differ in number");

        int global_completed = 0;
        for (const auto& fs : feature_sets)
        {
            // An extractor that produced nothing used to be skipped here, leaving the
            // run one feature set short with no sign of it.
            if (fs.vectors.empty())
                throw std::runtime_error(
                    "thesis: feature set \"" + fs.label + "\" has no vectors; nothing to classify");
            const std::size_t fs_index = static_cast<std::size_t>(&fs - feature_sets.data());
            std::optional<thesis::DegradedTestFeatures> degraded;
            if (degraded_features != nullptr)
            {
                const auto& dfs = (*degraded_features)[fs_index];
                if (dfs.label != fs.label)
                    throw std::logic_error("thesis: degraded feature set \"" + dfs.label +
                                           "\" is not the twin of \"" + fs.label + "\"");
                degraded = thesis::DegradedTestFeatures{&dfs.vectors,
                    cfg.degradation.scope.get() == "probes",
                    kEnrolUtterancesPerSpeaker};
            }
            auto result = thesis::run_classifier(view,
                fs.vectors,
                fs.label,
                cfg,
                scorer,
                global_bar,
                &global_completed,
                degraded ? &*degraded : nullptr);
            results.push_back(std::move(result));
        }

        pm.complete_bar(global_bar);
    }
    else
    {
        pm.log("[Thesis] classifier.enabled=false — Phase 00 run, stopping after ranking.");
    }

    write_outputs(cfg, view, results, scores);
}

// One repetition of the per-fold protocol (selection.enabled): extractor and hyperparameters
// chosen inside each outer fold (ThesisPerFold.hpp). `degraded_view` is the same samples with
// the degraded voice, or nullptr. `checkpoint` keeps the finished folds, or nullptr.
void run_once_per_fold(const thesis::ThesisConfig& cfg,
    const thesis::ThesisDatasetView& view,
    const thesis::ThesisDatasetView* degraded_view,
    thesis::CandidateFeatureCache& cache,
    const thesis::FoldCheckpoint* checkpoint)
{
    auto& pm = nn::progress::ProgressManager::instance();
    const uint32_t bar = pm.create_bar(
        "Thesis | " + cfg.experiment.run_tag, static_cast<float>(cfg.training.k_folds));
    pm.set_description(bar,
        cfg.classifier.type + " | " + cfg.classifier.text_mode + " | per-fold selection, " +
            std::to_string(cfg.training.k_folds) + "-fold CV");

    const statistics::GenuineImpostorEERScorer scorer(kEnrolUtterancesPerSpeaker);
    std::optional<thesis::PerFoldDegradation> degradation;
    if (degraded_view != nullptr)
        degradation = thesis::PerFoldDegradation{
            degraded_view, cfg.degradation.scope.get() == "probes", kEnrolUtterancesPerSpeaker};
    std::vector<thesis::ClassificationResult> results;
    results.push_back(thesis::run_per_fold(
        view, cfg, scorer, degradation ? &*degradation : nullptr, cache, bar, checkpoint));
    pm.complete_bar(bar);
    write_outputs(cfg, view, results, {});
    thesis::write_selection_csvs(cfg.dataset.results_dir, cfg.experiment.run_tag, results);
}
} // namespace

auto main(int argc, char* argv[]) -> int
{
    try
    {
        const thesis::ThesisCli cli = thesis::parse_cli(argc, argv);

        // ── 1. Load and validate profile ─────────────────────────────────────
        auto cfg = thesis::ThesisConfig::from_file(cli.config_path);
        cfg.validate();
        const thesis::RepeatRange repeats = thesis::repeat_range(cli, cfg.experiment.repeats);

        // Overall multi-profile banner. Each profile is a separate process and cannot know the
        // whole-run progress on its own, so the runner (run_thesis_profiles.sh) computes it and
        // hands the ready-made line in via THESIS_OVERALL. Logged first, it renders as a persistent
        // top line above the per-profile bars, mirroring the Meeting01 (Meeting01) TUI. Empty/unset
        // when run standalone, so the TUI is unchanged.
        if (const char* overall = std::getenv("THESIS_OVERALL");
            overall != nullptr && overall[0] != '\0')
        {
            nn::progress::ProgressManager::instance().log(std::string(overall));
        }

        // The per-fold protocol names no extractor of its own: it chooses one in each fold.
        const bool selects = cfg.classifier.enabled && cfg.selection.enabled;
        std::cout << "[Thesis] run_tag=" << cfg.experiment.run_tag
                  << " modality=" << cfg.dataset.modality << " strategy="
                  << (selects ? std::string("per-fold selection")
                              : cfg.feature_extraction.strategy.get())
                  << " repeats=" << cfg.experiment.repeats << " running=[" << repeats.first << ","
                  << repeats.last << ")\n";

        // The on-disk cache of the handcrafted candidates (FeatureDiskCache.hpp): read from the
        // environment before the (slow) dataset load, so a misconfiguration stops at once. A
        // fixed-configuration run never reads it, so there it is refused: set, it would read as
        // used.
        const std::optional<thesis::FeatureDiskCache> disk_cache =
            thesis::FeatureDiskCache::from_env();
        if (disk_cache && !selects)
            throw std::invalid_argument(
                "thesis: THESIS_FEATURE_CACHE is set, but this profile does not enable the "
                "per-fold protocol (selection.enabled), the only run that reads it; unset it");
        // The finished folds of a stopped run (FoldCheckpoint.hpp), likewise only per fold.
        const std::optional<thesis::FoldCheckpoint> checkpoint = thesis::FoldCheckpoint::from_env();
        if (checkpoint && !selects)
            throw std::invalid_argument(
                "thesis: THESIS_FOLD_CHECKPOINT is set, but this profile does not enable the "
                "per-fold protocol (selection.enabled), the only run that can go on from it; unset "
                "it");
        if (cli.warm_feature_cache && !selects)
            throw std::invalid_argument(
                "thesis: --warm-feature-cache needs a per-fold profile (selection.enabled)");
        if (cli.warm_degraded_cache &&
            !(cfg.degradation.enabled.declared() && cfg.degradation.enabled))
            throw std::invalid_argument(
                "thesis: --warm-degraded-cache needs a profile with degradation.enabled=true");
        auto degraded_cache = thesis::DegradedVoiceCache::from_env();
        if (cli.warm_degraded_cache &&
            (!degraded_cache || degraded_cache->mode() != thesis::DegradedVoiceCache::Mode::Write))
            throw std::invalid_argument(
                "thesis: --warm-degraded-cache needs THESIS_DEGRADED_CACHE with MODE=write");
        if (cli.score_only_choices && !selects)
            throw std::invalid_argument(
                "thesis: --score-only-choices needs a per-fold profile (selection.enabled)");
        std::optional<std::map<std::string, thesis::FoldChoice>> fold_choices;
        if (cli.score_only_choices)
            fold_choices =
                thesis::load_fold_choices(*cli.score_only_choices, cfg.experiment.seed_rule.get());

        // ── 2. Load dataset (once — identical across repeats) ────────────────
        auto view = thesis::load_dataset(cfg.dataset);
        {
            std::ostringstream oss;
            oss << "[Thesis] Loaded " << view.samples.size() << " samples from " << view.n_subjects
                << " subjects, " << view.n_stimuli << " stimuli.";
            nn::progress::ProgressManager::instance().log(oss.str());
        }

        thesis::CandidateFeatureCache candidate_cache; // shared by every repetition
        candidate_cache.disk = disk_cache ? &*disk_cache : nullptr;

        // The warm step: the ranked signal's handcrafted candidates into the disk cache, and
        // nothing else (no degradation, no fold, no output file).
        if (cli.warm_feature_cache)
        {
            const std::size_t n = thesis::warm_feature_cache(view, cfg, candidate_cache);
            nn::progress::ProgressManager::instance().log(
                "[Thesis] warm feature cache: " + std::to_string(n) +
                " handcrafted candidate(s) of " + cfg.selection.rank_modality.get() + " cached");
            nn::progress::ProgressManager::instance().shutdown();
            flushProgressAsync();
            return EXIT_SUCCESS;
        }
        if (cli.warm_degraded_cache)
        {
            thesis::ThesisDatasetView tmp = view;
            degraded_cache->apply(view, tmp, cfg.degradation);
            nn::progress::ProgressManager::instance().log(
                "[Thesis] warm degraded cache: " + std::to_string(tmp.samples.size()) +
                " sample(s) cached for profile=" + cfg.degradation.profile.get());
            nn::progress::ProgressManager::instance().shutdown();
            flushProgressAsync();
            return EXIT_SUCCESS;
        }

        // Handcrafted and PCA features are deterministic (no seed involved), so extract
        // once and share across repeats. AE-based extraction trains a network per
        // repeat seed and must stay inside the repeat loop.
        std::vector<thesis::FeatureSet> shared_features;
        const bool features_seed_independent =
            !selects && (cfg.feature_extraction.strategy != "autoencoder");
        if (features_seed_independent)
            shared_features = thesis::extract_features(view, cfg, /*on_model_trained=*/nullptr);

        const bool degrades = cfg.degradation.enabled.declared() && cfg.degradation.enabled;
        // Per-fold protocol: the degraded voices are a second view beside the clean one (each
        // fold fits its extractor on clean training rows, then extracts the degraded test rows).
        std::optional<thesis::ThesisDatasetView> degraded_view;
        if (selects && degrades)
        {
            degraded_view = view;
            if (degraded_cache)
                degraded_cache->apply(view, *degraded_view, cfg.degradation);
            else
                thesis::degrade_voices(*degraded_view, cfg.degradation);
        }

        // Simulated dysphonia: the same extractor over the degraded voices. The clean
        // features are taken first; the view's audio is then replaced (nothing after this
        // reads the clean audio). ThesisConfig refuses degradation with an autoencoder.
        std::optional<std::vector<thesis::FeatureSet>> degraded_features;
        if (!selects && degrades)
        {
            if (degraded_cache)
            {
                thesis::ThesisDatasetView tmp = view;
                degraded_cache->apply(view, tmp, cfg.degradation);
                view = std::move(tmp);
            }
            else
            {
                thesis::degrade_voices(view, cfg.degradation);
            }
            degraded_features = thesis::extract_features(view, cfg, /*on_model_trained=*/nullptr);
        }
        std::vector<thesis::ThesisConfig> finished; // whose saved folds can go
        // ── Repeat loop ───────────────────────────────────────────────────────
        for (int rep = repeats.first; rep < repeats.last; ++rep)
        {
            thesis::ThesisConfig rep_cfg = cfg;

            // Each repeat uses a different seed unless seed_deterministic=true. The key
            // exists only for repeats > 1 (one run has nothing to decide).
            if (cfg.experiment.repeats > 1 && !rep_cfg.experiment.seed_deterministic)
                rep_cfg.experiment.seed = rep_cfg.experiment.seed + static_cast<uint32_t>(rep);

            // Append repeat index to run_tag so output files don't overwrite.
            if (cfg.experiment.repeats > 1)
                rep_cfg.experiment.run_tag = cfg.experiment.run_tag + "_rep" + std::to_string(rep);

            if (cfg.experiment.repeats > 1)
            {
                std::ostringstream oss;
                oss << "[Thesis] === Repeat " << rep + 1 << "/" << cfg.experiment.repeats
                    << " (seed=" << rep_cfg.experiment.seed << ") ===";
                nn::progress::ProgressManager::instance().log(oss.str());
            }

            if (selects)
            {
                if (fold_choices)
                {
                    const statistics::GenuineImpostorEERScorer scorer(kEnrolUtterancesPerSpeaker);
                    std::optional<thesis::PerFoldDegradation> deg;
                    if (degraded_view)
                        deg = thesis::PerFoldDegradation{&*degraded_view,
                            rep_cfg.degradation.scope.get() == "probes",
                            kEnrolUtterancesPerSpeaker};
                    std::vector<thesis::ClassificationResult> results;
                    results.push_back(thesis::run_per_fold_score_only(view,
                        rep_cfg,
                        scorer,
                        deg ? &*deg : nullptr,
                        candidate_cache,
                        *fold_choices,
                        rep));
                    write_outputs(rep_cfg, view, results, {});
                    thesis::write_selection_csvs(
                        rep_cfg.dataset.results_dir, rep_cfg.experiment.run_tag, results);
                    continue;
                }
                run_once_per_fold(rep_cfg,
                    view,
                    degraded_view ? &*degraded_view : nullptr,
                    candidate_cache,
                    checkpoint ? &*checkpoint : nullptr);
                finished.push_back(std::move(rep_cfg));
                continue;
            }
            run_once(rep_cfg,
                view,
                features_seed_independent ? &shared_features : nullptr,
                degraded_features ? &*degraded_features : nullptr);
        }

        // Only now: a run of several repetitions stopped in the second would otherwise have lost
        // the folds of the first.
        if (checkpoint)
            for (const auto& c : finished) checkpoint->discard(c);

        nn::progress::ProgressManager::instance().shutdown();
        flushProgressAsync();

        return EXIT_SUCCESS;
    }
    catch (const std::exception& e)
    {
        std::cerr << "[Thesis] Error: " << e.what() << "\n";
        return EXIT_FAILURE;
    }
}
