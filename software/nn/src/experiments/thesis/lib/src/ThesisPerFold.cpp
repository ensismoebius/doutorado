/**
 * @file src/experiments/thesis/lib/src/ThesisPerFold.cpp
 * @brief The per-fold protocol (ThesisPerFold.hpp, .wiki/Experiments/Thesis-Per-Fold-Protocol.md).
 */
#include "ThesisPerFold.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <vector>

#include "IndexIntersection.hpp"
#include "ThesisClassifiers.hpp"
#include "ThesisParaconsistent.hpp"
#include "nlohmann/json.hpp"
#include "progress/ProgressManager.hpp"
#include "statistics/GroupKFoldPolicy.hpp"

namespace thesis
{

namespace
{

constexpr std::uint32_t kInnerSeedMix = 0xDEADBEEFU; // the nested CV's inner-fold seed rule

auto sorted_text_split(const std::vector<ThesisSample>& samples, const ThesisConfig& cfg)
    -> TextSplit
{
    TextSplit ts = make_text_split(samples, cfg.classifier.text_mode, cfg.experiment.seed);
    std::sort(ts.train_indices.begin(), ts.train_indices.end());
    std::sort(ts.test_indices.begin(), ts.test_indices.end());
    return ts;
}

auto speaker_groups(const std::vector<ThesisSample>& samples) -> std::vector<int>
{
    std::vector<int> groups;
    groups.reserve(samples.size());
    for (const auto& s : samples) groups.push_back(s.subject_id);
    return groups;
}

auto fmt_float(float v) -> std::string
{
    std::ostringstream oss;
    oss << v;
    return oss.str();
}

auto point_name(const GridPoint& p) -> std::string
{
    return "width " + std::to_string(p.hidden_width) + ", blocks " +
           std::to_string(p.residual_blocks) + ", lr " + fmt_float(p.learning_rate) + ", wd " +
           fmt_float(p.weight_decay);
}

/// The one FeatureSet a candidate config extracts.
auto only_set(std::vector<FeatureSet> sets, std::size_t n_samples, std::size_t candidate)
    -> FeatureSet
{
    if (sets.size() != 1)
        throw std::logic_error("ThesisPerFold: extractor candidate " + std::to_string(candidate) +
                               " produced " + std::to_string(sets.size()) + " feature sets, not 1");
    if (sets[0].vectors.size() != n_samples)
        throw std::logic_error("ThesisPerFold: extractor candidate " + std::to_string(candidate) +
                               " produced " + std::to_string(sets[0].vectors.size()) +
                               " vectors for " + std::to_string(n_samples) + " samples");
    return std::move(sets[0]);
}

auto is_handcrafted(const ThesisConfig& candidate) -> bool
{
    return candidate.feature_extraction.strategy == "handcrafted";
}

/// The on-disk cache and the fingerprint of the view it is asked about.
struct DiskLookup
{
    const FeatureDiskCache* cache = nullptr;
    std::uint64_t fingerprint = 0;
};

/// The features of candidate i for `modality`, its fitted parts (PCA, autoencoder) fitted on
/// `fit_rows` only. Handcrafted features fit nothing and come from the per-process cache, and,
/// with `disk`, from the on-disk one (its key: FeatureDiskCache.hpp).
auto candidate_features(const ThesisDatasetView& view,
    const ThesisConfig& cfg,
    std::size_t i,
    const std::string& modality,
    const std::vector<std::size_t>& fit_rows,
    std::map<std::pair<std::size_t, std::string>, FeatureSet>& cache,
    const DiskLookup* disk = nullptr) -> FeatureSet
{
    const ThesisConfig cand = cfg.candidate_config(i, modality);
    const std::size_t n = view.samples.size();
    if (!is_handcrafted(cand))
        return only_set(extract_features_fitted_on(view, cand, fit_rows, nullptr), n, i);
    const auto key = std::make_pair(i, modality);
    auto it = cache.find(key);
    if (it != cache.end()) return it->second;
    const auto extract = [&]() { return only_set(extract_features(view, cand, nullptr), n, i); };
    if (disk == nullptr) return cache.emplace(key, extract()).first->second;
    std::ostringstream disk_key;
    disk_key << "view=" << std::hex << disk->fingerprint << std::dec << "\nmodality=" << modality
             << "\nfeature_extraction=" << cand.declared_json()["feature_extraction"].dump();
    return cache.emplace(key, disk->cache->load_or_compute(disk_key.str(), n, extract))
        .first->second;
}

/// The disk lookup of the clean view, or nullptr without a disk cache.
auto clean_lookup(const ThesisDatasetView& view, CandidateFeatureCache& cache)
    -> std::optional<DiskLookup>
{
    if (cache.disk == nullptr) return std::nullopt;
    if (!cache.clean_fingerprint) cache.clean_fingerprint = view_fingerprint(view);
    return DiskLookup{cache.disk, *cache.clean_fingerprint};
}

/// The degraded twin of the fold's winner features. A fitted extractor (PCA, autoencoder) must
/// be the SAME model the clean features came from: it is refitted on a view whose training rows
/// keep the clean voice (the rows it is fitted on) and whose other rows carry the degraded one.
/// The fit reads only the training rows and seeds every frame by the sample's own index, so
/// the refit is the clean fit; the training rows of both extractions are compared bit for bit
/// to prove it, and a difference stops the run. Only test rows are read from the result.
auto degraded_features(const ThesisDatasetView& clean_view,
    const ThesisDatasetView& degraded_view,
    const ThesisConfig& cfg,
    std::size_t winner,
    const std::string& modality,
    const std::vector<std::size_t>& fit_rows,
    const FeatureSet& clean,
    CandidateFeatureCache& cache) -> FeatureSet
{
    const ThesisConfig cand = cfg.candidate_config(winner, modality);
    if (is_handcrafted(cand))
        return candidate_features(degraded_view, cfg, winner, modality, fit_rows, cache.degraded);

    ThesisDatasetView hybrid = degraded_view;
    for (std::size_t r : fit_rows) hybrid.samples.at(r).audio = clean_view.samples.at(r).audio;
    FeatureSet out = only_set(extract_features_fitted_on(hybrid, cand, fit_rows, nullptr),
        clean_view.samples.size(),
        winner);
    for (std::size_t r : fit_rows)
        if (out.vectors[r] != clean.vectors[r])
            throw std::runtime_error("ThesisPerFold: the degraded extraction of \"" + clean.label +
                                     "\" did not refit the clean model (training row " +
                                     std::to_string(r) + " differs)");
    return out;
}

/// Mean inner EER of every grid point, the jobs (point, inner fold) run in parallel; each job's
/// result goes to its own slot, so the outcome does not depend on the thread schedule.
void score_grid(const ThesisDatasetView& view,
    const FeatureSet& features,
    const ThesisConfig& cfg,
    const statistics::IEERScorer& scorer,
    const std::vector<InnerFoldRows>& inner,
    std::size_t outer_idx,
    std::vector<GridPoint>& grid)
{
    const auto n_inner = inner.size();
    std::vector<ThesisConfig> configs;
    configs.reserve(grid.size());
    for (auto& p : grid)
    {
        configs.push_back(grid_config(cfg, p));
        p.param_count = classifier_param_count(view, features.vectors, configs.back(), scorer);
        p.inner_eer.assign(n_inner, std::numeric_limits<double>::quiet_NaN());
        p.inner_eer_snorm.assign(n_inner, std::numeric_limits<double>::quiet_NaN());
        if (cfg.selection.score_hidden_layer) p.inner_eer_hidden.assign(n_inner, std::nullopt);
    }

    const auto n_jobs = static_cast<long>(grid.size() * n_inner);
    std::exception_ptr first_error;
    long first_error_job = -1;
#pragma omp parallel for schedule(dynamic, 1)
    for (long job = 0; job < n_jobs; ++job)
    {
        const auto g = static_cast<std::size_t>(job) / n_inner;
        const auto j = static_cast<std::size_t>(job) % n_inner;
        try
        {
            SplitRun split;
            split.fold = static_cast<int>(j);
            split.total_folds = static_cast<int>(n_inner);
            split.save_model = false;
            const FoldResult fr = run_split(view,
                features.vectors,
                features.label,
                configs[g],
                scorer,
                inner[j].train,
                inner[j].validation,
                split);
            grid[g].inner_eer[j] = fr.eer;
            if (fr.snorm) grid[g].inner_eer_snorm[j] = fr.snorm->eer_snorm;
            if (fr.hidden) grid[g].inner_eer_hidden[j] = fr.hidden->eer;
        }
        catch (...)
        {
#pragma omp critical(thesis_per_fold_grid_error)
            if (!first_error || job < first_error_job)
            {
                first_error = std::current_exception();
                first_error_job = job;
            }
        }
    }
    if (first_error)
    {
        const auto g = static_cast<std::size_t>(first_error_job) / n_inner;
        const auto j = static_cast<std::size_t>(first_error_job) % n_inner;
        try
        {
            std::rethrow_exception(first_error);
        }
        catch (const std::exception& e)
        {
            throw std::runtime_error("ThesisPerFold: outer fold " + std::to_string(outer_idx) +
                                     ", grid point " + point_name(grid[g]) + ", inner fold " +
                                     std::to_string(j) + ": " + e.what());
        }
    }
    for (auto& p : grid)
    {
        double sum = 0.0;
        for (double e : p.inner_eer)
        {
            if (!std::isfinite(e))
                throw std::logic_error(
                    "ThesisPerFold: grid point " + point_name(p) + " has a non-finite inner EER");
            sum += e;
        }
        p.mean_inner_eer = sum / static_cast<double>(n_inner);
        double snorm_sum = 0.0;
        bool has_snorm = true;
        for (double e : p.inner_eer_snorm)
        {
            if (!std::isfinite(e))
            {
                has_snorm = false;
                break;
            }
            snorm_sum += e;
        }
        if (has_snorm) p.mean_inner_eer_snorm = snorm_sum / static_cast<double>(n_inner);
        if (p.inner_eer_hidden.empty()) continue;
        double hidden_sum = 0.0;
        bool scorable = true;
        for (const auto& e : p.inner_eer_hidden)
        {
            scorable = scorable && e.has_value();
            hidden_sum += e.value_or(0.0); // read only when every fold has a value
        }
        if (scorable) p.mean_inner_eer_hidden = hidden_sum / static_cast<double>(n_inner);
    }
}

} // namespace

auto outer_fold_rows(const std::vector<ThesisSample>& samples, const ThesisConfig& cfg)
    -> std::vector<OuterFoldRows>
{
    const TextSplit ts = sorted_text_split(samples, cfg);
    const statistics::GroupKFoldPolicy policy(
        static_cast<std::size_t>(cfg.training.k_folds), true, cfg.experiment.seed);
    const auto splits = policy.make_splits(samples.size(), speaker_groups(samples));
    std::vector<OuterFoldRows> out;
    out.reserve(splits.size());
    for (std::size_t f = 0; f < splits.size(); ++f)
    {
        OuterFoldRows rows;
        rows.speaker_rows = splits[f].train_indices;
        std::sort(rows.speaker_rows.begin(), rows.speaker_rows.end());
        rows.train = intersect_indices(rows.speaker_rows, ts.train_indices);
        rows.test = intersect_indices(splits[f].test_indices, ts.test_indices);
        if (rows.train.empty() || rows.test.empty())
            throw std::runtime_error("ThesisPerFold: outer fold " + std::to_string(f) + " has " +
                                     std::to_string(rows.train.size()) + " train and " +
                                     std::to_string(rows.test.size()) +
                                     " test rows after the text split");
        out.push_back(std::move(rows));
    }
    return out;
}

auto inner_fold_rows(
    const std::vector<ThesisSample>& samples, const OuterFoldRows& outer, const ThesisConfig& cfg)
    -> std::vector<InnerFoldRows>
{
    const TextSplit ts = sorted_text_split(samples, cfg);
    std::vector<int> groups;
    groups.reserve(outer.speaker_rows.size());
    for (std::size_t r : outer.speaker_rows) groups.push_back(samples.at(r).subject_id);

    const statistics::GroupKFoldPolicy policy(static_cast<std::size_t>(cfg.selection.inner_k.get()),
        true,
        cfg.experiment.seed ^ kInnerSeedMix);
    const auto splits = policy.make_splits(outer.speaker_rows.size(), groups);
    const auto to_rows = [&](const std::vector<std::size_t>& local)
    {
        std::vector<std::size_t> rows;
        rows.reserve(local.size());
        for (std::size_t k : local) rows.push_back(outer.speaker_rows.at(k));
        return rows;
    };
    std::vector<InnerFoldRows> out;
    out.reserve(splits.size());
    for (std::size_t j = 0; j < splits.size(); ++j)
    {
        InnerFoldRows rows;
        rows.train = intersect_indices(to_rows(splits[j].train_indices), ts.train_indices);
        rows.validation = intersect_indices(to_rows(splits[j].test_indices), ts.test_indices);
        if (rows.train.empty() || rows.validation.empty())
            throw std::runtime_error("ThesisPerFold: inner fold " + std::to_string(j) + " has " +
                                     std::to_string(rows.train.size()) + " train and " +
                                     std::to_string(rows.validation.size()) +
                                     " validation rows after the text split");
        out.push_back(std::move(rows));
    }
    return out;
}

auto rank_extractors(const std::vector<ThesisSample>& samples,
    const std::vector<std::size_t>& rows,
    const std::vector<FeatureSet>& candidates) -> std::vector<ExtractorRank>
{
    if (rows.empty()) throw std::invalid_argument("ThesisPerFold: no rows to rank extractors on");
    if (candidates.empty()) throw std::invalid_argument("ThesisPerFold: no extractor candidates");
    std::vector<ThesisSample> sub_samples;
    sub_samples.reserve(rows.size());
    for (std::size_t i : rows)
    {
        ThesisSample s; // labels only: the score never reads the signals
        s.subject_id = samples.at(i).subject_id;
        s.stimulus = samples.at(i).stimulus;
        s.text_phrase = samples.at(i).text_phrase;
        sub_samples.push_back(std::move(s));
    }
    std::vector<ExtractorRank> ranks;
    ranks.reserve(candidates.size());
    for (const auto& fs : candidates)
    {
        FeatureSet sub{fs.label, {}};
        sub.vectors.reserve(rows.size());
        for (std::size_t i : rows) sub.vectors.push_back(fs.vectors.at(i));
        const double d = score_feature_set(sub_samples, sub).d_penalized;
        if (!std::isfinite(d))
            throw std::runtime_error(
                "ThesisPerFold: extractor \"" + fs.label + "\" has a non-finite D_pen");
        ranks.push_back({fs.label, d});
    }
    return ranks;
}

auto extractor_winner(const std::vector<ExtractorRank>& ranks) -> std::size_t
{
    if (ranks.empty()) throw std::invalid_argument("ThesisPerFold: no extractor to choose from");
    std::size_t best = 0;
    for (std::size_t i = 1; i < ranks.size(); ++i)
        if (ranks[i].d_penalized < ranks[best].d_penalized) best = i;
    return best;
}

auto grid_points(const ThesisConfig::Selection& selection) -> std::vector<GridPoint>
{
    std::vector<GridPoint> grid;
    for (int w : selection.hidden_widths.get())
        for (int b : selection.residual_blocks.get())
            for (float lr : selection.learning_rates.get())
                for (float wd : selection.weight_decays.get())
                {
                    GridPoint p;
                    p.hidden_width = w;
                    p.residual_blocks = b;
                    p.learning_rate = lr;
                    p.weight_decay = wd;
                    grid.push_back(p);
                }
    if (grid.empty()) throw std::invalid_argument("ThesisPerFold: the grid is empty");
    return grid;
}

auto grid_config(const ThesisConfig& cfg, const GridPoint& point) -> ThesisConfig
{
    ThesisConfig c = cfg;
    c.classifier.layer_spec =
        std::vector<std::string>{"linear:" + std::to_string(point.hidden_width) + ":relu",
            "residual:" + std::to_string(point.residual_blocks + 1),
            "linear:N_speakers:identity"};
    c.training.learning_rate = point.learning_rate;
    c.training.weight_decay = point.weight_decay;
    return c;
}

auto grid_winner(const std::vector<GridPoint>& grid) -> std::size_t
{
    if (grid.empty()) throw std::invalid_argument("ThesisPerFold: no grid point to choose from");
    std::size_t best = 0;
    for (std::size_t g = 1; g < grid.size(); ++g)
    {
        const auto& p = grid[g];
        const auto& b = grid[best];
        if (p.mean_inner_eer < b.mean_inner_eer ||
            (p.mean_inner_eer == b.mean_inner_eer && p.param_count < b.param_count))
            best = g;
    }
    return best;
}

auto hidden_grid_winner(const std::vector<GridPoint>& grid) -> std::size_t
{
    std::optional<std::size_t> best;
    double best_eer = 0.0; // read only once best is set
    for (std::size_t g = 0; g < grid.size(); ++g)
    {
        const auto& eer = grid[g].mean_inner_eer_hidden;
        if (!eer) continue;
        if (!best || *eer < best_eer ||
            (*eer == best_eer && grid[g].param_count < grid[*best].param_count))
        {
            best = g;
            best_eer = *eer;
        }
    }
    if (!best)
        throw std::runtime_error(
            "ThesisPerFold: every grid point left some validation sample with an all-zero last "
            "hidden layer, so none can be chosen for it. Look at the spike rates of this cell, or "
            "run it with selection.score_hidden_layer false.");
    return *best;
}

auto warm_feature_cache(
    const ThesisDatasetView& view, const ThesisConfig& cfg, CandidateFeatureCache& cache)
    -> std::size_t
{
    if (!(cfg.classifier.enabled && cfg.selection.enabled))
        throw std::invalid_argument(
            "ThesisPerFold: --warm-feature-cache needs a per-fold profile (selection.enabled)");
    if (cache.disk == nullptr || cache.disk->mode() != FeatureDiskCache::Mode::Write)
        throw std::invalid_argument(
            "ThesisPerFold: --warm-feature-cache needs THESIS_FEATURE_CACHE with "
            "THESIS_FEATURE_CACHE_MODE=write");
    const auto disk = clean_lookup(view, cache);
    if (!disk) throw std::logic_error("ThesisPerFold: the disk cache vanished");
    const DiskLookup lookup = *disk;
    const std::string& rank_modality = cfg.selection.rank_modality;
    std::size_t warmed = 0;
    for (std::size_t i = 0; i < cfg.selection.extractor_candidates.size(); ++i)
    {
        if (!is_handcrafted(cfg.candidate_config(i, rank_modality))) continue;
        // fit_rows are not read for a handcrafted candidate (it fits nothing).
        (void) candidate_features(view, cfg, i, rank_modality, {}, cache.clean, &lookup);
        ++warmed;
    }
    return warmed;
}

auto per_fold_label(const ThesisConfig& cfg) -> std::string
{
    const std::string& modality = cfg.dataset.modality;
    if (modality == "fused") return "per-fold-fused-" + cfg.dataset.fusion_mode.get();
    return "per-fold-" + modality;
}

auto run_per_fold(const ThesisDatasetView& view,
    const ThesisConfig& cfg,
    const statistics::IEERScorer& scorer,
    const PerFoldDegradation* degradation,
    CandidateFeatureCache& cache,
    uint32_t global_bar_id,
    const FoldCheckpoint* checkpoint) -> ClassificationResult
{
    if (!cfg.selection.enabled)
        throw std::logic_error("ThesisPerFold: the profile does not enable selection");
    if (degradation != nullptr &&
        (degradation->view == nullptr || degradation->view->samples.size() != view.samples.size()))
        throw std::invalid_argument("ThesisPerFold: the degraded view is not the clean one's twin");

    auto& pm = nn::progress::ProgressManager::instance();
    const std::string& modality = cfg.dataset.modality;
    const std::string& rank_modality = cfg.selection.rank_modality;
    const bool network = cfg.classifier.type != "cosine";
    const std::size_t n_candidates = cfg.selection.extractor_candidates.size();
    const auto folds = outer_fold_rows(view.samples, cfg);
    const int total = static_cast<int>(folds.size());

    ClassificationResult result;
    result.feature_set_label = per_fold_label(cfg);
    result.classifier_type = cfg.classifier.type;
    result.text_mode = cfg.classifier.text_mode;
    const std::uint64_t fingerprint = checkpoint != nullptr ? view_fingerprint(view) : 0;

    for (std::size_t f = 0; f < folds.size(); ++f)
    {
        if (checkpoint != nullptr)
            if (auto saved = checkpoint->load(cfg, fingerprint, static_cast<int>(f)))
            {
                pm.log("[Thesis] per-fold " + std::to_string(f) +
                       ": finished before the run was stopped, read from " +
                       checkpoint->path_for(cfg, static_cast<int>(f)));
                result.outer_folds.push_back(std::move(*saved));
                if (global_bar_id != 0) pm.update_bar(global_bar_id, static_cast<float>(f + 1));
                continue;
            }
        const OuterFoldRows& rows = folds[f];
        const auto t0 = std::chrono::steady_clock::now();
        FoldSelection sel;

        // 1-2. Every candidate on the fold's training rows; the winner by D_pen on them.
        std::vector<FeatureSet> ranked;
        ranked.reserve(n_candidates);
        const auto disk = clean_lookup(view, cache);
        for (std::size_t i = 0; i < n_candidates; ++i)
            ranked.push_back(candidate_features(
                view, cfg, i, rank_modality, rows.train, cache.clean, disk ? &*disk : nullptr));
        sel.extractors = rank_extractors(view.samples, rows.train, ranked);
        sel.extractor_index = extractor_winner(sel.extractors);

        // 3. The winner's features of the profile's own signal.
        FeatureSet features =
            modality == rank_modality
                ? std::move(ranked[sel.extractor_index])
                : candidate_features(
                      view, cfg, sel.extractor_index, modality, rows.train, cache.clean);
        ranked.clear();

        // 4. The grid on the inner folds (the cosine control has nothing to tune).
        ThesisConfig fold_cfg = cfg;
        if (network)
        {
            sel.grid = grid_points(cfg.selection);
            score_grid(
                view, features, cfg, scorer, inner_fold_rows(view.samples, rows, cfg), f, sel.grid);
            sel.grid_index = grid_winner(sel.grid);
            fold_cfg = grid_config(cfg, sel.grid[sel.grid_index]);
            sel.param_count = sel.grid[sel.grid_index].param_count;
        }

        // 5. Refit on every training row, score the test rows once.
        std::optional<FeatureSet> degraded;
        std::optional<DegradedTestFeatures> degraded_test;
        if (degradation != nullptr)
        {
            degraded = degraded_features(view,
                *degradation->view,
                cfg,
                sel.extractor_index,
                modality,
                rows.train,
                features,
                cache);
            degraded_test = DegradedTestFeatures{
                &degraded->vectors, degradation->enrol_clean, degradation->enrol_per_speaker};
        }
        SplitRun split;
        split.fold = static_cast<int>(f);
        split.total_folds = total;
        split.save_model = network;
        split.degraded = degraded_test ? &*degraded_test : nullptr;
        split.global_bar_id = global_bar_id;
        FoldResult fr = run_split(view,
            features.vectors,
            result.feature_set_label,
            fold_cfg,
            scorer,
            rows.train,
            rows.test,
            split);
        // 6. The same two steps for the hidden layer, on its own winner. The refit above serves
        // both when the winners coincide; otherwise save the hidden winner as fold_<f>_hidden.bin
        // (by temporarily writing under a _hidden tag suffix? No: save directly via
        // fr.hidden->model_path).
        if (network && cfg.selection.score_hidden_layer)
        {
            sel.hidden_grid_index = hidden_grid_winner(sel.grid);
            if (*sel.hidden_grid_index != sel.grid_index)
            {
                ThesisConfig hidden_cfg = grid_config(cfg, sel.grid[*sel.hidden_grid_index]);
                hidden_cfg.experiment.run_tag = cfg.experiment.run_tag.get() + "_hidden";
                SplitRun again = split;
                again.save_model =
                    true; // saved separately so models/<run_tag>/ keeps output winner
                const FoldResult hr = run_split(view,
                    features.vectors,
                    result.feature_set_label,
                    hidden_cfg,
                    scorer,
                    rows.train,
                    rows.test,
                    again);
                fr.hidden = hr.hidden;
                if (fr.hidden) fr.hidden->model_path = hr.model_path;
            }
            else if (fr.hidden)
            {
                fr.hidden->model_path = fr.model_path;
            }
        }
        // train_ms stays the refit's (comparable with the fixed-configuration run); the
        // choosing — extraction, ranking, search, refit and test — is timed as a whole.
        sel.fold_ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0)
                .count();
        fr.selection = std::move(sel);

        {
            const auto& s = *fr.selection;
            std::ostringstream oss;
            oss << "[Thesis] per-fold " << f << ": extractor " << s.extractor_index << " ("
                << s.extractors[s.extractor_index].label << ", D_pen "
                << s.extractors[s.extractor_index].d_penalized << ")";
            if (network)
                oss << ", " << point_name(s.grid[s.grid_index]) << " (inner EER "
                    << s.grid[s.grid_index].mean_inner_eer << ")";
            oss << ", test EER " << fr.eer;
            pm.log(oss.str());
        }
        if (checkpoint != nullptr) checkpoint->save(cfg, fingerprint, fr);
        result.outer_folds.push_back(std::move(fr));
        if (global_bar_id != 0) pm.update_bar(global_bar_id, static_cast<float>(f + 1));
    }

    compute_aggregate_stats(result);
    result.param_count = std::nullopt; // per fold: FoldResult::selection->param_count
    return result;
}

namespace
{

// Minimal FIPS 180-4 SHA-256 (zero external deps) for verifying fold_choices.json inputs_sha256.
struct Sha256
{
    std::array<std::uint32_t, 8> h{0x6a09e667u,
        0xbb67ae85u,
        0x3c6ef372u,
        0xa54ff53au,
        0x510e527fu,
        0x9b05688cu,
        0x1f83d9abu,
        0x5be0cd19u};
    std::array<std::uint8_t, 64> buf{};
    std::size_t buf_len = 0;
    std::uint64_t total_bits = 0;

    static constexpr std::uint32_t rotr(std::uint32_t x, unsigned n)
    {
        return (x >> n) | (x << (32u - n));
    }

    void compress(const std::uint8_t* p)
    {
        static constexpr std::array<std::uint32_t, 64> k{0x428a2f98u,
            0x71374491u,
            0xb5c0fbcfu,
            0xe9b5dba5u,
            0x3956c25bu,
            0x59f111f1u,
            0x923f82a4u,
            0xab1c5ed5u,
            0xd807aa98u,
            0x12835b01u,
            0x243185beu,
            0x550c7dc3u,
            0x72be5d74u,
            0x80deb1feu,
            0x9bdc06a7u,
            0xc19bf174u,
            0xe49b69c1u,
            0xefbe4786u,
            0x0fc19dc6u,
            0x240ca1ccu,
            0x2de92c6fu,
            0x4a7484aau,
            0x5cb0a9dcu,
            0x76f988dau,
            0x983e5152u,
            0xa831c66du,
            0xb00327c8u,
            0xbf597fc7u,
            0xc6e00bf3u,
            0xd5a79147u,
            0x06ca6351u,
            0x14292967u,
            0x27b70a85u,
            0x2e1b2138u,
            0x4d2c6dfcu,
            0x53380d13u,
            0x650a7354u,
            0x766a0abbu,
            0x81c2c92eu,
            0x92722c85u,
            0xa2bfe8a1u,
            0xa81a664bu,
            0xc24b8b70u,
            0xc76c51a3u,
            0xd192e819u,
            0xd6990624u,
            0xf40e3585u,
            0x106aa070u,
            0x19a4c116u,
            0x1e376c08u,
            0x2748774cu,
            0x34b0bcb5u,
            0x391c0cb3u,
            0x4ed8aa4au,
            0x5b9cca4fu,
            0x682e6ff3u,
            0x748f82eeu,
            0x78a5636fu,
            0x84c87814u,
            0x8cc70208u,
            0x90befffau,
            0xa4506cebu,
            0xbef9a3f7u,
            0xc67178f2u};
        std::array<std::uint32_t, 64> w{};
        for (std::size_t i = 0; i < 16; ++i)
            w[i] = (static_cast<std::uint32_t>(p[4 * i]) << 24U) |
                   (static_cast<std::uint32_t>(p[4 * i + 1]) << 16U) |
                   (static_cast<std::uint32_t>(p[4 * i + 2]) << 8U) |
                   static_cast<std::uint32_t>(p[4 * i + 3]);
        for (std::size_t i = 16; i < 64; ++i)
        {
            const std::uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3U);
            const std::uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10U);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        auto [a, b, c, d, e, f, g, hh] = h;
        for (std::size_t i = 0; i < 64; ++i)
        {
            const std::uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            const std::uint32_t ch = (e & f) ^ ((~e) & g);
            const std::uint32_t temp1 = hh + S1 + ch + k[i] + w[i];
            const std::uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            const std::uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            const std::uint32_t temp2 = S0 + maj;
            hh = g;
            g = f;
            f = e;
            e = d + temp1;
            d = c;
            c = b;
            b = a;
            a = temp1 + temp2;
        }
        h[0] += a;
        h[1] += b;
        h[2] += c;
        h[3] += d;
        h[4] += e;
        h[5] += f;
        h[6] += g;
        h[7] += hh;
    }

    void update(const std::uint8_t* data, std::size_t len)
    {
        total_bits += static_cast<std::uint64_t>(len) * 8u;
        while (len > 0)
        {
            const std::size_t take = std::min(len, 64u - buf_len);
            std::copy_n(data, take, buf.data() + buf_len);
            buf_len += take;
            data += take;
            len -= take;
            if (buf_len == 64)
            {
                compress(buf.data());
                buf_len = 0;
            }
        }
    }

    void update(const std::string& s)
    {
        update(reinterpret_cast<const std::uint8_t*>(s.data()), s.size());
    }

    auto hex() -> std::string
    {
        const std::uint64_t bits = total_bits;
        const std::uint8_t pad = 0x80;
        update(&pad, 1);
        const std::uint8_t zero = 0;
        while (buf_len != 56) update(&zero, 1);
        std::array<std::uint8_t, 8> len_be{};
        for (std::size_t i = 0; i < 8; ++i)
            len_be[7 - i] = static_cast<std::uint8_t>(bits >> (8U * i));
        update(len_be.data(), 8);
        std::ostringstream oss;
        oss << std::hex << std::setfill('0');
        for (std::uint32_t w : h) oss << std::setw(8) << w;
        return oss.str();
    }
};

auto sha256_file_hex(const std::filesystem::path& p) -> std::string
{
    std::ifstream is(p, std::ios::binary);
    if (!is)
        throw std::runtime_error("ThesisPerFold: missing input file for hashing: " + p.string());
    Sha256 sha;
    std::array<char, 65536> chunk{};
    while (is)
    {
        is.read(chunk.data(), static_cast<std::streamsize>(chunk.size()));
        const auto n = static_cast<std::size_t>(is.gcount());
        if (n > 0) sha.update(reinterpret_cast<const std::uint8_t*>(chunk.data()), n);
    }
    return sha.hex();
}

} // namespace

auto load_fold_choices(const std::string& path, const std::string& expected_seed_rule)
    -> std::map<std::string, FoldChoice>
{
    std::ifstream is(path);
    if (!is) throw std::runtime_error("ThesisPerFold: cannot open fold choices file: " + path);
    nlohmann::json j;
    try
    {
        j = nlohmann::json::parse(is);
    }
    catch (const std::exception& e)
    {
        throw std::runtime_error(
            "ThesisPerFold: invalid JSON in fold choices file " + path + ": " + e.what());
    }
    const std::string rule = j.at("seed_rule").get<std::string>();
    if (rule != expected_seed_rule)
        throw std::runtime_error("ThesisPerFold: fold choices seed_rule is \"" + rule +
                                 "\", expected \"" + expected_seed_rule + "\"");
    if (!j.contains("inputs") || !j["inputs"].is_object() || j["inputs"].empty())
        throw std::runtime_error(
            "ThesisPerFold: fold choices file has no recorded inputs: " + path);
    const std::string recorded_sha = j.at("inputs_sha256").get<std::string>();
    std::vector<std::string> rels;
    rels.reserve(j["inputs"].size());
    for (auto it = j["inputs"].begin(); it != j["inputs"].end(); ++it) rels.push_back(it.key());
    std::sort(rels.begin(), rels.end());
    Sha256 combined;
    for (const auto& rel : rels)
    {
        const std::filesystem::path rp(rel);
        if (rp.is_absolute())
            throw std::runtime_error("ThesisPerFold: fold choices input path is absolute: " + rel);
        const std::string file_sha = sha256_file_hex(rp);
        combined.update(rel);
        combined.update(std::string(1, '\0'));
        combined.update(file_sha);
        combined.update(std::string(1, '\n'));
    }
    if (combined.hex() != recorded_sha)
        throw std::runtime_error(
            "ThesisPerFold: fold choices inputs_sha256 mismatch (stale file): " + path);
    const auto& obj = j.at("choices");
    if (!obj.is_object() || obj.empty())
        throw std::runtime_error("ThesisPerFold: fold choices file has no choices: " + path);
    std::map<std::string, FoldChoice> out;
    for (auto it = obj.begin(); it != obj.end(); ++it)
    {
        const auto& c = it.value();
        FoldChoice fc;
        fc.model_path = c.at("model_path").get<std::string>();
        ScoredNetwork& n = fc.network;
        n.layer = c.at("layer").get<std::string>();
        if (n.layer != "output" && n.layer != "hidden")
            throw std::runtime_error("ThesisPerFold: invalid layer \"" + n.layer +
                                     "\" in fold choices for key \"" + it.key() + "\"");
        n.residual_shortcut = c.at("residual_shortcut").get<bool>();
        if (c.contains("surrogate")) n.surrogate = c["surrogate"].get<std::string>();
        if (c.contains("membrane_reset")) n.membrane_reset = c["membrane_reset"].get<std::string>();
        if (c.contains("snn_time_steps")) n.snn_time_steps = c["snn_time_steps"].get<int>();
        if (c.contains("activation")) n.activation = c["activation"].get<std::string>();
        n.trained_in = c.at("summary_path").get<std::string>();
        fc.selection = fold_selection_from_text(c.at("selection").dump());
        if (fc.selection.grid_index >= fc.selection.grid.size() ||
            fc.selection.extractor_index >= fc.selection.extractors.size())
            throw std::runtime_error("ThesisPerFold: fold choices for key \"" + it.key() +
                                     "\" name a winner that is not in their own lists");
        n.residual_blocks = fc.selection.grid[fc.selection.grid_index].residual_blocks;
        fc.test_eer = c.at("test_eer").get<double>();
        out.emplace(it.key(), std::move(fc));
    }
    return out;
}

void score_by_hidden_layer(FoldResult& fold)
{
    if (!fold.hidden || !fold.hidden->eer || !fold.hidden->auc)
        throw std::runtime_error("ThesisPerFold: the hidden layer of " + fold.model_path +
                                 " could not be scored (" +
                                 std::to_string(fold.hidden ? fold.hidden->zero_embeddings : 0) +
                                 " recordings without any activation)");
    if (!fold.hidden->energy)
        throw std::runtime_error("ThesisPerFold: the hidden layer of " + fold.model_path +
                                 " has no hidden-layer energy recorded (refusing whole-network "
                                 "energy as a substitute)");
    fold.eer = *fold.hidden->eer;
    fold.auc = *fold.hidden->auc;
    fold.snorm = fold.hidden->snorm;
    fold.energy = *fold.hidden->energy;
    // Note: accuracy, f1, precision, recall, specificity, and infer_ms remain from the whole
    // network pass (accuracy/F1 require the output layer logits).
}

namespace
{
/// A field of the chosen network. The profile's own value may be another, so it never stands in.
template <typename T>
auto stated(const std::optional<T>& field, const char* name, const std::string& key) -> const T&
{
    if (!field)
        throw std::runtime_error(
            "ThesisPerFold: the choice for key \"" + key + "\" does not state " + name);
    return *field;
}
} // namespace

auto run_per_fold_score_only(const ThesisDatasetView& view,
    const ThesisConfig& cfg,
    const statistics::IEERScorer& scorer,
    const PerFoldDegradation* degradation,
    CandidateFeatureCache& cache,
    const std::map<std::string, FoldChoice>& choices,
    int rep,
    uint32_t global_bar_id) -> ClassificationResult
{
    if (!cfg.classifier.enabled || !cfg.selection.enabled)
        throw std::logic_error("ThesisPerFold: score-only needs a per-fold classifier profile");
    if (cfg.classifier.type == "cosine")
        throw std::invalid_argument("ThesisPerFold: score-only refused for cosine control");

    const std::string base = cfg.dataset.source.get();
    const std::string modality = cfg.dataset.modality.get();
    const std::string text_short =
        cfg.classifier.text_mode.get() == "independent" ? "indep" : "dep";
    const std::string clf_type = cfg.classifier.type.get();
    const auto folds = outer_fold_rows(view.samples, cfg);
    const int total = static_cast<int>(folds.size());
    const auto disk = clean_lookup(view, cache);

    ClassificationResult result;
    result.feature_set_label = per_fold_label(cfg);
    result.classifier_type = clf_type;
    result.text_mode = cfg.classifier.text_mode.get();

    std::string key_start = base;
    for (const std::string& part :
        {modality, text_short, clf_type, "rep" + std::to_string(rep), std::string("fold")})
        key_start.append("/").append(part);

    for (std::size_t f = 0; f < folds.size(); ++f)
    {
        const std::string key = key_start + std::to_string(f);
        const auto it = choices.find(key);
        if (it == choices.end())
            throw std::runtime_error(
                "ThesisPerFold: score-only missing choice for key \"" + key + "\"");
        const FoldChoice& fc = it->second;
        const std::size_t extractor = fc.selection.extractor_index;
        if (fc.selection.extractors.size() != cfg.selection.extractor_candidates.size())
            throw std::runtime_error("ThesisPerFold: the choice for key \"" + key + "\" ranks " +
                                     std::to_string(fc.selection.extractors.size()) +
                                     " extractors, the profile lists " +
                                     std::to_string(cfg.selection.extractor_candidates.size()));
        const auto fold_start = std::chrono::steady_clock::now();

        const OuterFoldRows& rows = folds[f];
        FeatureSet features = candidate_features(view,
            cfg,
            extractor,
            modality,
            rows.train,
            cache.clean,
            // The disk cache holds the signal the extractors are ranked on; a fusion is computed.
            disk && modality == cfg.selection.rank_modality.get() ? &*disk : nullptr);

        std::optional<FeatureSet> degraded;
        std::optional<DegradedTestFeatures> degraded_test;
        if (degradation != nullptr)
        {
            degraded = degraded_features(
                view, *degradation->view, cfg, extractor, modality, rows.train, features, cache);
            degraded_test = DegradedTestFeatures{
                &degraded->vectors, degradation->enrol_clean, degradation->enrol_per_speaker};
        }

        ThesisConfig fold_cfg = grid_config(cfg, fc.selection.grid[fc.selection.grid_index]);
        fold_cfg.classifier.residual_shortcut = fc.network.residual_shortcut;
        if (clf_type == "dsnn")
        {
            fold_cfg.training.surrogate = stated(fc.network.surrogate, "surrogate", key);
            fold_cfg.training.membrane_reset =
                stated(fc.network.membrane_reset, "membrane_reset", key);
            fold_cfg.training.snn_time_steps =
                stated(fc.network.snn_time_steps, "snn_time_steps", key);
        }
        else
        {
            fold_cfg.training.activation = stated(fc.network.activation, "activation", key);
        }

        const bool by_hidden_layer = fc.network.layer == "hidden";
        if (by_hidden_layer) fold_cfg.selection.score_hidden_layer = true;
        SplitRun split;
        split.fold = static_cast<int>(f);
        split.total_folds = total;
        split.save_model = false;
        split.degraded = degraded_test ? &*degraded_test : nullptr;
        split.global_bar_id = global_bar_id;
        FoldResult fr = score_saved_split(view,
            features.vectors,
            result.feature_set_label,
            fold_cfg,
            scorer,
            rows.train,
            rows.test,
            split,
            fc.model_path);
        if (by_hidden_layer) score_by_hidden_layer(fr);
        // The same network on the same clean rows gives the same numbers. The tolerance only covers
        // the decimal digits of the CSV the choice was read from; one trial more or less accepted
        // moves the EER by far more.
        constexpr double kSameEer = 1e-6;
        if (degradation == nullptr && !(std::abs(fr.eer - fc.test_eer) <= kSameEer))
            throw std::runtime_error("ThesisPerFold: clean score-only EER mismatch on key \"" +
                                     key + "\": got " + std::to_string(fr.eer) + ", expected " +
                                     std::to_string(fc.test_eer));
        fr.network = fc.network;
        fr.selection = fc.selection;
        fr.selection->fold_ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - fold_start)
                .count();
        {
            std::ostringstream oss;
            oss << "[Thesis] per-fold " << f << ": score-only extractor " << extractor << " ("
                << features.label << "), layer " << fc.network.layer << ", "
                << point_name(fc.selection.grid[fc.selection.grid_index])
                << (fc.network.residual_shortcut ? " skip" : " plain") << ", test EER " << fr.eer;
            nn::progress::ProgressManager::instance().log(oss.str());
        }
        result.outer_folds.push_back(std::move(fr));
        if (global_bar_id != 0)
            nn::progress::ProgressManager::instance().update_bar(
                global_bar_id, static_cast<float>(f + 1));
    }
    compute_aggregate_stats(result, /*score_only=*/true);
    result.param_count = std::nullopt;
    return result;
}

} // namespace thesis
