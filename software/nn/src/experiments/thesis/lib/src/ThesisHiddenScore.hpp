/**
 * @file ThesisHiddenScore.hpp
 * @brief Rule Z hidden-layer verification scoring (thesis library only; eer_scorer.cpp stays
 * strict).
 *
 * When every embedding is non-zero, delegates verbatim to score_embeddings() /
 * score_norm::score_fold() so results are bit-for-bit identical to today's. When any enrolment
 * mean, probe, or cohort vector is all-zero (Rule Z, decided 2026-12-28):
 *   - cosine(a, b) == 0.0 whenever a or b is all-zero (both zero -> 0.0, never 1.0),
 *   - the trial stays in the EER/AUC denominator,
 *   - S-norm divides by sd only when sd > 0.0; a constant cohort (sd == 0.0) maps to 0.0 instead of
 *     throwing or dividing by zero,
 *   - zero_embeddings and cohort_zero_embeddings counts are always recorded.
 */
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <map>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "FoldResult.hpp"
#include "statistics/eer_scorer.hpp"
#include "statistics/score_norm.hpp"

namespace thesis::hidden_rule_z
{

inline auto is_zero_vec(const std::vector<float>& v) -> bool
{
    return std::all_of(v.begin(), v.end(), [](float x) { return x == 0.0F; });
}

inline auto count_zero_vecs(const std::vector<std::vector<float>>& rows) -> std::size_t
{
    return static_cast<std::size_t>(
        std::count_if(rows.begin(), rows.end(), [](const auto& r) { return is_zero_vec(r); }));
}

/// Rule Z cosine similarity: 0.0 if either vector is all-zero (including both zero).
inline auto cosine_or_zero(const std::vector<float>& a, const std::vector<float>& b) -> double
{
    if (a.size() != b.size()) throw std::invalid_argument("hidden_rule_z: vector size mismatch");
    if (is_zero_vec(a) || is_zero_vec(b)) return 0.0;
    double dot = 0.0;
    double na = 0.0;
    double nb = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i)
    {
        const double ai = static_cast<double>(a[i]);
        const double bi = static_cast<double>(b[i]);
        if (!std::isfinite(ai) || !std::isfinite(bi))
            throw std::invalid_argument("hidden_rule_z: non-finite embedding");
        dot += ai * bi;
        na += ai * ai;
        nb += bi * bi;
    }
    const double denom = std::sqrt(na * nb);
    if (!(denom > 0.0)) return 0.0;
    const double c = dot / denom;
    if (!std::isfinite(c)) throw std::invalid_argument("hidden_rule_z: non-finite cosine");
    return c;
}

/// Speaker-equal weighted cohort stats allowing sd == 0 (constant cohort -> sd = 0.0, no throw).
inline auto safe_cohort_stats(const std::vector<double>& scores,
    const statistics::snorm::CohortWeights& cw) -> statistics::snorm::CohortStats
{
    double mean = 0.0;
    for (std::size_t i = 0; i < scores.size(); ++i) mean += cw.weights[i] * scores[i];
    double var = 0.0;
    for (std::size_t i = 0; i < scores.size(); ++i)
    {
        const double d = scores[i] - mean;
        var += cw.weights[i] * d * d;
    }
    return {mean, std::sqrt(var)};
}

inline auto safe_norm(double s, const statistics::snorm::CohortStats& st) -> double
{
    return (st.sd > 0.0) ? (s - st.mean) / st.sd : 0.0;
}

/// Score hidden-layer trials under Rule Z (raw EER/AUC + optional S-norm).
/// Caller passes the zero counts already computed; caller uses score_embeddings() when both are 0
/// for bit-exact parity with the pre-Rule-Z path.
inline auto score_with_zeros(const std::vector<std::vector<float>>& test_emb,
    const std::vector<int>& test_labels,
    std::size_t n_enroll,
    const std::vector<std::vector<float>>* cohort_emb,
    const std::vector<int>* cohort_labels,
    std::size_t zero_test,
    std::size_t zero_cohort) -> HiddenLayerScore
{
    HiddenLayerScore out;
    out.zero_embeddings = zero_test;
    out.cohort_zero_embeddings = zero_cohort;

    const bool want_snorm =
        cohort_emb != nullptr && cohort_labels != nullptr && !cohort_emb->empty() && n_enroll > 0U;
    if (want_snorm) statistics::snorm::validate_disjoint_cohort(*cohort_labels, test_labels);

    std::vector<int> speaker_order;
    std::map<int, std::vector<std::size_t>> by_spk;
    for (std::size_t i = 0; i < test_labels.size(); ++i)
    {
        if (by_spk.find(test_labels[i]) == by_spk.end()) speaker_order.push_back(test_labels[i]);
        by_spk[test_labels[i]].push_back(i);
    }
    if (speaker_order.size() < 2U)
        throw std::invalid_argument("hidden_rule_z: need at least 2 test speakers");

    statistics::snorm::CohortWeights cw;
    if (want_snorm) cw = statistics::snorm::CohortWeights::build(*cohort_labels);

    std::map<int, std::vector<float>> tmpl;
    std::map<int, statistics::snorm::CohortStats> z_stats;
    std::vector<double> cscores;
    if (want_snorm) cscores.resize(cohort_emb->size());
    double cohort_mean_sum = 0.0;

    for (int spk : speaker_order)
    {
        const auto& idxs = by_spk.at(spk);
        if (idxs.size() <= n_enroll)
            throw std::invalid_argument(
                "hidden_rule_z: speaker " + std::to_string(spk) + " lacks probe sample");
        std::vector<float> avg(test_emb[idxs[0]].size(), 0.0F);
        for (std::size_t k = 0; k < n_enroll; ++k)
            for (std::size_t d = 0; d < avg.size(); ++d) avg[d] += test_emb[idxs[k]][d];
        for (float& x : avg) x /= static_cast<float>(n_enroll);
        if (want_snorm)
        {
            for (std::size_t i = 0; i < cohort_emb->size(); ++i)
                cscores[i] = cosine_or_zero(avg, (*cohort_emb)[i]);
            const auto st = safe_cohort_stats(cscores, cw);
            cohort_mean_sum += st.mean;
            z_stats[spk] = st;
        }
        tmpl[spk] = std::move(avg);
    }

    std::vector<std::pair<float, bool>> tr_raw, tr_z, tr_t, tr_s;
    for (int spk : speaker_order)
    {
        const auto& idxs = by_spk.at(spk);
        for (std::size_t p = n_enroll; p < idxs.size(); ++p)
        {
            const auto& probe = test_emb[idxs[p]];
            statistics::snorm::CohortStats t_st;
            if (want_snorm)
            {
                for (std::size_t i = 0; i < cohort_emb->size(); ++i)
                    cscores[i] = cosine_or_zero(probe, (*cohort_emb)[i]);
                t_st = safe_cohort_stats(cscores, cw);
            }
            for (int e_spk : speaker_order)
            {
                const double s = cosine_or_zero(probe, tmpl.at(e_spk));
                const bool is_gen = (e_spk == spk);
                tr_raw.emplace_back(static_cast<float>(s), is_gen);
                if (want_snorm)
                {
                    const double sz = safe_norm(s, z_stats.at(e_spk));
                    const double st = safe_norm(s, t_st);
                    tr_z.emplace_back(static_cast<float>(sz), is_gen);
                    tr_t.emplace_back(static_cast<float>(st), is_gen);
                    tr_s.emplace_back(static_cast<float>(0.5 * (sz + st)), is_gen);
                }
            }
        }
    }

    out.auc = statistics::mann_whitney_auc(tr_raw);
    out.eer = statistics::eer_from_trials(std::move(tr_raw));
    if (want_snorm)
    {
        SnormMetrics sm;
        sm.auc_snorm = statistics::mann_whitney_auc(tr_s);
        sm.eer_snorm = statistics::eer_from_trials(std::move(tr_s));
        sm.eer_znorm = statistics::eer_from_trials(std::move(tr_z));
        sm.eer_tnorm = statistics::eer_from_trials(std::move(tr_t));
        sm.mean_cohort_score = cohort_mean_sum / static_cast<double>(speaker_order.size());
        out.snorm = sm;
    }
    return out;
}

} // namespace thesis::hidden_rule_z
