/**
 * @file score_norm.hpp
 * @brief Symmetric score normalization (S-norm, Z-norm, T-norm) — Matejka et al., Interspeech 2017.
 *
 * Uses speaker-equal-weighted mean and weighted population variance over all cohort recordings
 * (each speaker carries total weight 1 / n_speakers), with speaker weights computed ONCE per fold.
 *
 * A cohort whose scores are all equal (a network that gives one output for every input) cannot
 * scale a score. Equal means up to kMinCohortSpread, the rounding of the cosines. score_fold()
 * then gives the normalized score 0.0, keeps the trial and counts the case in
 * SnormResult::constant_cohorts, so a collapsed network is reported and does not stop the run; its
 * raw EER is unaffected. The single-score functions stay strict and throw.
 *
 * Reuses statistics::eer_from_trials / mann_whitney_auc so raw EER/AUC share one definition.
 */
#pragma once

#include <algorithm>
#include <cmath>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "statistics/eer_scorer.hpp"

namespace statistics::snorm
{

/// Cohort scores closer than this (largest minus smallest) are equal: the cosines come from float
/// unit vectors, so equal inputs give scores up to about 1e-7 apart, and whether that ends as an sd
/// of 0 or of 1e-17 depends on the CPU. Measured 2026-12-28: at most 3e-8 in collapsed networks
/// (9030 cohorts), at least 0.33 in healthy ones (5418 cohorts).
inline constexpr double kMinCohortSpread = 1e-6;

struct CohortStats
{
    double mean = 0.0;
    double sd = 0.0;
};

/// Precomputed speaker-equal weights for one fold's cohort (no std::map per probe).
struct CohortWeights
{
    std::vector<double> weights;
    std::size_t n_speakers = 0;

    static auto build(const std::vector<int>& speaker_ids) -> CohortWeights
    {
        if (speaker_ids.empty())
            throw std::invalid_argument("score_norm: cohort speaker_ids must be non-empty");
        std::map<int, std::size_t> counts;
        for (int id : speaker_ids) ++counts[id];
        CohortWeights out;
        out.n_speakers = counts.size();
        const double inv_spk = 1.0 / static_cast<double>(out.n_speakers);
        out.weights.reserve(speaker_ids.size());
        for (int id : speaker_ids)
            out.weights.push_back(inv_spk / static_cast<double>(counts.at(id)));
        return out;
    }
};

struct SnormResult
{
    double eer_raw = 0.0;
    double auc_raw = 0.0;
    double eer_snorm = 0.0;
    double auc_snorm = 0.0;
    double eer_znorm = 0.0;
    double eer_tnorm = 0.0;
    double mean_cohort_score = 0.0;
    /// Enrolments and probes whose cohort scores were all equal (normalized score 0.0).
    std::size_t constant_cohorts = 0;
};

inline void require_finite(double v, const char* what)
{
    if (!std::isfinite(v))
        throw std::invalid_argument(std::string("score_norm: non-finite ") + what);
}

inline void require_positive_sd(double sd, const char* what)
{
    require_finite(sd, what);
    if (sd <= 0.0)
        throw std::invalid_argument(std::string("score_norm: zero or negative sd for ") + what);
}

/// Speaker-equal-weighted mean and population sd; a constant cohort gives sd == 0 exactly.
inline auto cohort_stats_or_constant(const std::vector<double>& scores, const CohortWeights& cw)
    -> CohortStats
{
    if (scores.empty() || scores.size() != cw.weights.size())
        throw std::invalid_argument(
            "score_norm: cohort scores and weights must be non-empty and equal length");
    double mean = 0.0;
    for (std::size_t i = 0; i < scores.size(); ++i)
    {
        require_finite(scores[i], "cohort score");
        mean += cw.weights[i] * scores[i];
    }
    require_finite(mean, "cohort mean");

    const auto [lowest, highest] = std::minmax_element(scores.begin(), scores.end());
    if (*highest - *lowest < kMinCohortSpread) return {mean, 0.0};

    double var = 0.0;
    for (std::size_t i = 0; i < scores.size(); ++i)
    {
        const double d = scores[i] - mean;
        var += cw.weights[i] * d * d;
    }
    const double sd = std::sqrt(var);
    require_finite(sd, "cohort sd");
    return {mean, sd};
}

/// The same, refusing a constant cohort.
inline auto cohort_stats(const std::vector<double>& scores, const CohortWeights& cw) -> CohortStats
{
    const CohortStats st = cohort_stats_or_constant(scores, cw);
    require_positive_sd(st.sd, "cohort");
    return st;
}

/// (s - mean) / sd, or 0.0 for a constant cohort; the caller counts those.
inline auto norm_or_zero(double s, const CohortStats& st) -> double
{
    require_finite(s, "score");
    return st.sd > 0.0 ? (s - st.mean) / st.sd : 0.0;
}

/// Convenience overload computing CohortWeights directly.
inline auto cohort_stats(const std::vector<double>& scores, const std::vector<int>& speaker_ids)
    -> CohortStats
{
    return cohort_stats(scores, CohortWeights::build(speaker_ids));
}

/// Refuse any cohort containing a test speaker.
inline void validate_disjoint_cohort(
    const std::vector<int>& cohort_speakers, const std::vector<int>& test_speakers)
{
    std::set<int> test_set(test_speakers.begin(), test_speakers.end());
    for (int id : cohort_speakers)
        if (test_set.count(id) > 0)
            throw std::invalid_argument(
                "score_norm: test speaker " + std::to_string(id) + " appears in cohort");
}

inline auto z_norm(double s, const CohortStats& enroll) -> double
{
    require_finite(s, "score");
    require_positive_sd(enroll.sd, "enroll");
    return (s - enroll.mean) / enroll.sd;
}

inline auto t_norm(double s, const CohortStats& test) -> double
{
    require_finite(s, "score");
    require_positive_sd(test.sd, "test");
    return (s - test.mean) / test.sd;
}

/// Matejka et al. (2017) eq. (5): S-norm = 0.5 * (Z-norm + T-norm).
inline auto s_norm(double s, const CohortStats& enroll, const CohortStats& test) -> double
{
    return 0.5 * (z_norm(s, enroll) + t_norm(s, test));
}

inline auto l2_normalized_copy(const std::vector<float>& v) -> std::vector<float>
{
    if (v.empty()) throw std::invalid_argument("score_norm: empty vector");
    double norm_sq = 0.0;
    for (float x : v)
    {
        if (!std::isfinite(x)) throw std::invalid_argument("score_norm: non-finite embedding");
        norm_sq += static_cast<double>(x) * static_cast<double>(x);
    }
    const double norm = std::sqrt(norm_sq);
    if (!std::isfinite(norm) || norm <= 0.0)
        throw std::invalid_argument("score_norm: zero or non-finite vector norm");
    std::vector<float> out(v.size());
    for (std::size_t i = 0; i < v.size(); ++i) out[i] = static_cast<float>(v[i] / norm);
    return out;
}

inline auto dot_cosine(const std::vector<float>& unit_a, const std::vector<float>& unit_b) -> double
{
    if (unit_a.size() != unit_b.size())
        throw std::invalid_argument("score_norm: vector size mismatch");
    double s = 0.0;
    for (std::size_t i = 0; i < unit_a.size(); ++i)
        s += static_cast<double>(unit_a[i]) * static_cast<double>(unit_b[i]);
    require_finite(s, "cosine");
    return s;
}

/// Compute raw + Z-norm + T-norm + S-norm EER/AUC and mean cohort score for one fold.
/// Uses statistics::eer_from_trials / mann_whitney_auc (single definition).
inline auto score_fold(const std::vector<std::vector<float>>& test_emb,
    const std::vector<int>& test_labels,
    const std::vector<std::vector<float>>& cohort_emb,
    const std::vector<int>& cohort_labels,
    std::size_t n_enroll = 1U) -> SnormResult
{
    validate_disjoint_cohort(cohort_labels, test_labels);
    if (test_emb.size() != test_labels.size() || cohort_emb.size() != cohort_labels.size())
        throw std::invalid_argument("score_norm: embedding/label size mismatch");

    // Precompute normalized cohort embeddings and speaker weights ONCE per fold.
    const CohortWeights cw = CohortWeights::build(cohort_labels);
    std::vector<std::vector<float>> unit_cohort;
    unit_cohort.reserve(cohort_emb.size());
    for (const auto& c : cohort_emb) unit_cohort.push_back(l2_normalized_copy(c));

    // Group test samples by speaker in insertion order.
    std::vector<int> speaker_order;
    std::map<int, std::vector<std::size_t>> by_spk;
    for (std::size_t i = 0; i < test_labels.size(); ++i)
    {
        if (by_spk.find(test_labels[i]) == by_spk.end()) speaker_order.push_back(test_labels[i]);
        by_spk[test_labels[i]].push_back(i);
    }
    if (speaker_order.size() < 2U)
        throw std::invalid_argument("score_norm: need at least 2 test speakers");

    // Build L2-normalized enrolment templates + their Z-norm cohort stats.
    std::map<int, std::vector<float>> tmpl;
    std::map<int, CohortStats> z_stats;
    std::vector<double> cscores(unit_cohort.size());
    double cohort_mean_sum = 0.0;
    std::size_t constant_cohorts = 0;

    for (int spk : speaker_order)
    {
        const auto& idxs = by_spk.at(spk);
        if (idxs.size() <= n_enroll)
            throw std::invalid_argument(
                "score_norm: speaker " + std::to_string(spk) + " lacks probe sample");
        std::vector<float> avg(test_emb[idxs[0]].size(), 0.0F);
        for (std::size_t k = 0; k < n_enroll; ++k)
            for (std::size_t d = 0; d < avg.size(); ++d) avg[d] += test_emb[idxs[k]][d];
        for (float& x : avg) x /= static_cast<float>(n_enroll);
        auto u = l2_normalized_copy(avg);
        for (std::size_t i = 0; i < unit_cohort.size(); ++i)
            cscores[i] = dot_cosine(u, unit_cohort[i]);
        const auto st = cohort_stats_or_constant(cscores, cw);
        if (st.sd == 0.0) ++constant_cohorts;
        cohort_mean_sum += st.mean;
        tmpl[spk] = std::move(u);
        z_stats[spk] = st;
    }

    std::vector<std::pair<float, bool>> tr_raw, tr_z, tr_t, tr_s;
    for (int spk : speaker_order)
    {
        const auto& idxs = by_spk.at(spk);
        for (std::size_t p = n_enroll; p < idxs.size(); ++p)
        {
            const auto u_probe = l2_normalized_copy(test_emb[idxs[p]]);
            for (std::size_t i = 0; i < unit_cohort.size(); ++i)
                cscores[i] = dot_cosine(u_probe, unit_cohort[i]);
            const auto t_st = cohort_stats_or_constant(cscores, cw);
            if (t_st.sd == 0.0) ++constant_cohorts;

            for (int e_spk : speaker_order)
            {
                const double s = dot_cosine(u_probe, tmpl.at(e_spk));
                const bool is_gen = (e_spk == spk);
                const double sz = norm_or_zero(s, z_stats.at(e_spk));
                const double st = norm_or_zero(s, t_st);
                const double ss = 0.5 * (sz + st);
                tr_raw.emplace_back(static_cast<float>(s), is_gen);
                tr_z.emplace_back(static_cast<float>(sz), is_gen);
                tr_t.emplace_back(static_cast<float>(st), is_gen);
                tr_s.emplace_back(static_cast<float>(ss), is_gen);
            }
        }
    }

    SnormResult res;
    res.auc_raw = statistics::mann_whitney_auc(tr_raw);
    res.eer_raw = statistics::eer_from_trials(std::move(tr_raw));
    res.auc_snorm = statistics::mann_whitney_auc(tr_s);
    res.eer_snorm = statistics::eer_from_trials(std::move(tr_s));
    res.eer_znorm = statistics::eer_from_trials(std::move(tr_z));
    res.eer_tnorm = statistics::eer_from_trials(std::move(tr_t));
    res.mean_cohort_score = cohort_mean_sum / static_cast<double>(speaker_order.size());
    res.constant_cohorts = constant_cohorts;
    return res;
}

} // namespace statistics::snorm
