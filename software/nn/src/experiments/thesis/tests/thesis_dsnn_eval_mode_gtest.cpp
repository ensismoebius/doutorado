// The DSNN's evaluation mode (tdBN running statistics) and its per-layer spike statistics.
//
// Before ModelEvalScope, nothing called train(false): a tdBN-enabled DSNN normalised a test batch
// by the batch's own statistics, so one sample's logits depended on the other test samples, and
// the running averages absorbed the test data. These tests pin the fixed behaviour and keep a
// negative control that shows the old behaviour is detectable.

#include <gtest/gtest.h>

#include <cmath>
#include <optional>
#include <stdexcept>

#include "../lib/src/ThesisDsnnClassifier.hpp"
#include "utility/ModelEvalScope.hpp"

using namespace thesis;

namespace
{

constexpr int kIn = 6;
constexpr int kHidden = 8;
constexpr int kOut = 3;

auto make_batch(nn::Index rows, float scale) -> nn::Tensor
{
    nn::Tensor x(rows, kIn);
    for (nn::Index i = 0; i < rows; ++i)
        for (nn::Index j = 0; j < kIn; ++j)
            x.at(i, j) = scale * static_cast<float>(((i * 7) + (j * 3)) % 5) - scale;
    return x;
}

auto first_row(const nn::Tensor& x) -> nn::Tensor
{
    nn::Tensor r(1, x.cols());
    for (nn::Index j = 0; j < x.cols(); ++j) r.at(0, j) = x.at(0, j);
    return r;
}

auto max_row0_diff(const nn::Tensor& a, const nn::Tensor& b) -> float
{
    float d = 0.0f;
    for (nn::Index c = 0; c < a.cols(); ++c) d = std::fmax(d, std::fabs(a.at(0, c) - b.at(0, c)));
    return d;
}

auto running_mean(const ThesisDsnnClassifier& m) -> nn::Tensor
{
    return m.state_dict().at("tdbn_in.running_mean");
}

auto warmed_tdbn_dsnn() -> ThesisDsnnClassifier
{
    ThesisDsnnClassifier m(kIn, kHidden, kOut, /*depth=*/2, 42u, std::nullopt, 1.0f);
    const nn::Tensor train = make_batch(16, 1.5f);
    for (int k = 0; k < 20; ++k) (void) m.forward(train, true); // accumulate running stats
    return m;
}

} // namespace

TEST(DsnnEvalMode, TdbnSampleOutputDoesNotDependOnTheOtherSamples)
{
    ThesisDsnnClassifier m = warmed_tdbn_dsnn();
    const nn::Tensor batch = make_batch(10, 2.0f);
    nn::Tensor alone;
    nn::Tensor together;
    {
        ModelEvalScope scope(m);
        alone = m.forward(first_row(batch), false);
        together = m.forward(batch, false);
    }
    EXPECT_LT(max_row0_diff(alone, together), 1e-5f);
}

TEST(DsnnEvalMode, NegativeControlTrainingModeLetsTheBatchLeakIn)
{
    // Without the scope the layer stays in training mode: the old evaluation path.
    ThesisDsnnClassifier m = warmed_tdbn_dsnn();
    const nn::Tensor batch = make_batch(10, 2.0f);
    const nn::Tensor alone = m.forward(first_row(batch), false);
    const nn::Tensor together = m.forward(batch, false);
    EXPECT_GT(max_row0_diff(alone, together), 1e-3f);
}

TEST(DsnnEvalMode, EvaluationLeavesTheRunningStatisticsAlone)
{
    ThesisDsnnClassifier m = warmed_tdbn_dsnn();
    const nn::Tensor before = running_mean(m);
    {
        ModelEvalScope scope(m);
        (void) m.forward(make_batch(10, 7.0f), false);
    }
    const nn::Tensor after = running_mean(m);
    for (nn::Index c = 0; c < before.cols(); ++c) EXPECT_EQ(before.at(0, c), after.at(0, c));
}

TEST(DsnnEvalMode, TheScopeRestoresTrainingMode)
{
    ThesisDsnnClassifier m = warmed_tdbn_dsnn();
    {
        ModelEvalScope scope(m);
        (void) m.forward(make_batch(4, 1.0f), false);
    }
    const nn::Tensor before = running_mean(m);
    (void) m.forward(make_batch(10, 7.0f), true); // training again: the averages move
    const nn::Tensor after = running_mean(m);
    float moved = 0.0f;
    for (nn::Index c = 0; c < before.cols(); ++c)
        moved = std::fmax(moved, std::fabs(before.at(0, c) - after.at(0, c)));
    EXPECT_GT(moved, 1e-4f);
}

TEST(DsnnLayerStats, OneEntryPerLifLayerAfterAnEvaluationPass)
{
    ThesisDsnnClassifier m(kIn, kHidden, kOut, /*depth=*/3, 7u, std::nullopt, std::nullopt);
    (void) m.forward(make_batch(5, 2.0f), false);
    const auto stats = m.layer_spike_stats();
    ASSERT_EQ(stats.size(), 3u); // input LIF + 2 residual blocks
    for (const auto& s : stats)
    {
        EXPECT_GE(s.rate, 0.0);
        EXPECT_LE(s.rate, 1.0);
        EXPECT_GE(s.silent_share, 0.0);
        EXPECT_LE(s.silent_share, 1.0);
    }
}

TEST(DsnnLayerStats, ZeroInputLeavesEveryNeuronSilent)
{
    // Kaiming init sets the biases to 0, so a zero input gives a zero current and no spike.
    ThesisDsnnClassifier m(kIn, kHidden, kOut, /*depth=*/2, 7u, std::nullopt, std::nullopt);
    (void) m.forward(make_batch(4, 0.0f), false);
    for (const auto& s : m.layer_spike_stats())
    {
        EXPECT_EQ(s.rate, 0.0);
        EXPECT_EQ(s.silent_share, 1.0);
    }
}

TEST(DsnnLayerStats, RefusedAfterATrainingPass)
{
    ThesisDsnnClassifier m(kIn, kHidden, kOut, /*depth=*/2, 7u, std::nullopt, std::nullopt);
    (void) m.forward(make_batch(4, 2.0f), true);
    EXPECT_THROW((void) m.layer_spike_stats(), std::logic_error);
}
