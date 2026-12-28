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
