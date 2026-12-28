#include <gtest/gtest.h>

#include <cmath>
#include <stdexcept>
#include <utility>
#include <vector>

#include "statistics/eer_scorer.hpp"
#include "statistics/score_norm.hpp"

namespace sn = statistics::snorm;

TEST(ScoreNorm, ThesisWorkedExamples)
{
    EXPECT_NEAR(sn::s_norm(0.80, {0.50, 0.10}, {0.76, 0.08}), 1.75, 1e-12);
    EXPECT_NEAR(sn::s_norm(0.70, {0.50, 0.10}, {0.40, 0.08}), 2.875, 1e-12);
}

TEST(ScoreNorm, UnequalRecordingsPerSpeakerEqualWeight)
{
    const auto cw = sn::CohortWeights::build({1, 1, 1, 2});
    EXPECT_EQ(cw.n_speakers, 2u);
    const auto st = sn::cohort_stats({0.0, 0.0, 0.0, 2.0}, cw);
    EXPECT_NEAR(st.mean, 1.0, 1e-12);
    EXPECT_NEAR(st.sd, 1.0, 1e-12);
}

TEST(ScoreNorm, ZeroSdThrows)
{
    EXPECT_THROW(sn::cohort_stats({0.5, 0.5, 0.5}, {1, 2, 3}), std::invalid_argument);
    EXPECT_THROW(sn::z_norm(0.5, {0.5, 0.0}), std::invalid_argument);
    EXPECT_THROW(sn::t_norm(0.5, {0.5, 0.0}), std::invalid_argument);
    EXPECT_THROW(sn::s_norm(0.5, {0.5, 0.1}, {0.5, 0.0}), std::invalid_argument);
}

TEST(ScoreNorm, TestSpeakerInCohortRefused)
{
    EXPECT_NO_THROW(sn::validate_disjoint_cohort({1, 2, 3}, {4, 5}));
    EXPECT_THROW(sn::validate_disjoint_cohort({1, 2, 4}, {4, 5}), std::invalid_argument);
}

TEST(ScoreNorm, RawMetricsSharedAndFiftyPercentToZeroExample)
{
    const std::vector<std::pair<float, bool>> raw_trials = {
        {0.8f, true}, {0.2f, true}, {0.5f, false}, {-0.1f, false}};
    EXPECT_NEAR(statistics::eer_from_trials(raw_trials), 0.5, 1e-6);

    const sn::CohortStats eA{0.5, 0.1}, eB{-0.1, 0.1};
    const std::vector<std::pair<float, bool>> sn_trials = {
        {static_cast<float>(sn::s_norm(0.8, eA, eA)), true},
        {static_cast<float>(sn::s_norm(0.2, eB, eB)), true},
        {static_cast<float>(sn::s_norm(0.5, eA, eA)), false},
        {static_cast<float>(sn::s_norm(-0.1, eB, eB)), false},
    };
    EXPECT_NEAR(statistics::eer_from_trials(sn_trials), 0.0, 1e-6);
    EXPECT_NEAR(statistics::mann_whitney_auc(sn_trials), 1.0, 1e-6);
}

// A collapsed network answers every input with one vector. phase01 stopped on it (2026-12-28).
TEST(ScoreNorm, CollapsedNetworkIsScoredAndCounted)
{
    const std::vector<std::vector<float>> test(4, {0.3f, -0.7f, 0.2f});
    const std::vector<std::vector<float>> cohort(3, {0.3f, -0.7f, 0.2f});
    const auto r = sn::score_fold(test, {0, 0, 1, 1}, cohort, {10, 11, 12}, 1U);
    EXPECT_DOUBLE_EQ(r.eer_raw, 0.5);
    EXPECT_DOUBLE_EQ(r.eer_snorm, 0.5);
    EXPECT_DOUBLE_EQ(r.auc_snorm, 0.5);
    EXPECT_DOUBLE_EQ(r.eer_znorm, 0.5);
    EXPECT_DOUBLE_EQ(r.eer_tnorm, 0.5);
    EXPECT_EQ(r.constant_cohorts, 4U);
}

// The same network with the last bit of its outputs different between recordings, as SIMD code
// gives: it must be counted too, and the count must not depend on the CPU.
TEST(ScoreNorm, RoundingIsNotSpread)
{
    const float up = std::nextafter(0.3f, 1.0f);
    const std::vector<std::vector<float>> test = {
        {0.3f, -0.7f, 0.2f}, {up, -0.7f, 0.2f}, {0.3f, -0.7f, 0.2f}, {up, -0.7f, 0.2f}};
    const std::vector<std::vector<float>> cohort = {
        {up, -0.7f, 0.2f}, {0.3f, -0.7f, 0.2f}, {up, -0.7f, 0.2f}};
    const auto r = sn::score_fold(test, {0, 0, 1, 1}, cohort, {10, 11, 12}, 1U);
    EXPECT_EQ(r.constant_cohorts, 4U);
    EXPECT_DOUBLE_EQ(r.eer_snorm, 0.5);
    EXPECT_THROW(sn::cohort_stats({0.5, 0.5 + 1e-9, 0.5}, {1, 2, 3}), std::invalid_argument);
}

TEST(ScoreNorm, ConstantCohortCountsEveryEnrolmentAndProbe)
{
    // Orthogonal to the whole cohort: every cohort score is exactly 0, so sd == 0.
    const std::vector<std::vector<float>> test = {
        {1.0f, 0.0f, 0.0f}, {1.0f, 0.0f, 0.0f}, {0.0f, 1.0f, 0.0f}, {0.0f, 1.0f, 0.0f}};
    const std::vector<std::vector<float>> cohort(3, {0.0f, 0.0f, 1.0f});
    const auto r = sn::score_fold(test, {0, 0, 1, 1}, cohort, {10, 11, 12}, 1U);
    EXPECT_EQ(r.constant_cohorts, 4U); // 2 enrolments + 2 probes
    EXPECT_DOUBLE_EQ(r.eer_raw, 0.0);  // the raw score is untouched
    EXPECT_DOUBLE_EQ(r.eer_snorm, 0.5);

    const std::vector<std::vector<float>> varied = {
        {1.0f, 0.2f, 0.1f}, {0.2f, 1.0f, 0.3f}, {0.4f, 0.1f, 1.0f}};
    const auto v = sn::score_fold(test, {0, 0, 1, 1}, varied, {10, 11, 12}, 1U);
    EXPECT_EQ(v.constant_cohorts, 0U);
    EXPECT_DOUBLE_EQ(v.eer_snorm, 0.0);
}
