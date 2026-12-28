// The DSNN's evaluation mode (tdBN running statistics) and its per-layer spike statistics.
//
// Before ModelEvalScope, nothing called train(false): a tdBN-enabled DSNN normalised a test batch
// by the batch's own statistics, so one sample's logits depended on the other test samples, and
// the running averages absorbed the test data. These tests pin the fixed behaviour and keep a
// negative control that shows the old behaviour is detectable.

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <map>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "../lib/src/ThesisAnnClassifier.hpp"
#include "../lib/src/ThesisDsnnClassifier.hpp"
#include "utility/ModelEvalScope.hpp"

using namespace thesis;

namespace
{

constexpr int kIn = 6;
constexpr int kHidden = 8;
constexpr int kOut = 3;
// The LIF neurons of the profiles of record.
auto record_neuron() -> DsnnNeuron
{
    return {16, "zero", "exponential"};
}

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
    ThesisDsnnClassifier m(
        kIn, kHidden, kOut, /*depth=*/2, 42u, std::nullopt, 1.0f, record_neuron(), true);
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
    ThesisDsnnClassifier m(
        kIn, kHidden, kOut, /*depth=*/3, 7u, std::nullopt, std::nullopt, record_neuron(), true);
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
    ThesisDsnnClassifier m(
        kIn, kHidden, kOut, /*depth=*/2, 7u, std::nullopt, std::nullopt, record_neuron(), true);
    (void) m.forward(make_batch(4, 0.0f), false);
    for (const auto& s : m.layer_spike_stats())
    {
        EXPECT_EQ(s.rate, 0.0);
        EXPECT_EQ(s.silent_share, 1.0);
    }
}

TEST(DsnnLayerStats, RefusedAfterATrainingPass)
{
    ThesisDsnnClassifier m(
        kIn, kHidden, kOut, /*depth=*/2, 7u, std::nullopt, std::nullopt, record_neuron(), true);
    (void) m.forward(make_batch(4, 2.0f), true);
    EXPECT_THROW((void) m.layer_spike_stats(), std::logic_error);
}

// Constant current 0.8 into one LIF (R = C = V_th = 1, beta = exp(-1) = 0.3679), membrane before
// the reset and what is left after a spike:
//   zero:     0.8, 1.0943 spike -> 0, 0.8, 1.0943 spike -> 0, ...    steps 2, 4, 6
//   subtract: 0.8, 1.0943 spike -> 0.0943, 0.8347, 1.1071 spike -> 0.1071, 0.8394, 1.1088 spike
// The spikes agree there and the membranes do not; the excess is what the reset throws away.
TEST(DsnnNeuronOptions, SubtractKeepsTheExcessThatZeroDiscards)
{
    const auto membrane_after = [](const std::string& reset, int steps)
    {
        const auto lif = make_dsnn_lif(DsnnNeuron{steps, reset, "exponential"});
        nn::Tensor x(steps, 1);
        for (nn::Index t = 0; t < steps; ++t) x.at(t, 0) = 0.8F;
        (void) lif->forward(x, false);
        return lif->v_mem.at(0, 0);
    };
    EXPECT_FLOAT_EQ(membrane_after("zero", 2), 0.0F);
    EXPECT_NEAR(membrane_after("subtract", 2), 0.0943F, 1e-4F);
    EXPECT_FLOAT_EQ(membrane_after("zero", 4), 0.0F);
    EXPECT_NEAR(membrane_after("subtract", 4), 0.1071F, 1e-4F);
}

TEST(DsnnNeuronOptions, EachOptionReachesTheNetwork)
{
    const nn::Tensor x = make_batch(5, 2.0f);
    const auto trained_grad = [&](const DsnnNeuron& n)
    {
        ThesisDsnnClassifier m(
            kIn, kHidden, kOut, /*depth=*/3, 7u, std::nullopt, std::nullopt, n, true);
        const nn::Tensor y = m.forward(x, true);
        nn::Tensor g(y.rows(), y.cols());
        for (nn::Index i = 0; i < g.rows(); ++i)
            for (nn::Index j = 0; j < g.cols(); ++j) g.at(i, j) = 1.0F;
        return m.backward(g);
    };
    const auto logits = [&](const DsnnNeuron& n)
    {
        ThesisDsnnClassifier m(
            kIn, kHidden, kOut, /*depth=*/3, 7u, std::nullopt, std::nullopt, n, true);
        return m.forward(x, false);
    };
    const auto max_diff = [](const nn::Tensor& a, const nn::Tensor& b)
    {
        float d = 0.0F;
        for (nn::Index i = 0; i < a.rows(); ++i)
            for (nn::Index j = 0; j < a.cols(); ++j)
                d = std::max(d, std::fabs(a.at(i, j) - b.at(i, j)));
        return d;
    };
    const nn::Tensor base = logits(record_neuron());
    EXPECT_EQ(max_diff(base, logits(record_neuron())), 0.0F);
    EXPECT_GT(max_diff(base, logits({16, "subtract", "exponential"})), 1e-4F);
    EXPECT_GT(max_diff(base, logits({8, "zero", "exponential"})), 1e-4F);
    EXPECT_GT(max_diff(base, logits({32, "zero", "exponential"})), 1e-4F);
    // The surrogate exists only in the backward pass: same outputs, other gradients.
    for (const char* shape : {"fast_sigmoid", "sigmoid", "piecewise_linear"})
    {
        const DsnnNeuron other{16, "zero", shape};
        EXPECT_EQ(max_diff(base, logits(other)), 0.0F) << shape;
        EXPECT_GT(max_diff(trained_grad(record_neuron()), trained_grad(other)), 1e-6F) << shape;
    }
}

// The comparison of shapes is fair only if the shape is all that changes: every surrogate has
// height 1 at the threshold and area 2 (trapezoid over +-400; the fast sigmoid's tail beyond is
// 0.005).
TEST(DsnnNeuronOptions, SurrogatesShareHeightAndArea)
{
    constexpr float kVth = 1.0F;
    const std::vector<std::pair<const char*, float>> at_half{// h(V_th + 0.5), SymPy
        {"exponential", 0.606531F},
        {"fast_sigmoid", 0.444444F},
        {"sigmoid", 0.786448F},
        {"piecewise_linear", 0.75F}};
    for (const auto& [name, half] : at_half)
    {
        const auto s = make_surrogate(name);
        EXPECT_FLOAT_EQ(s->calculate_scalar(kVth, kVth), 1.0F) << name;
        EXPECT_NEAR(s->calculate_scalar(kVth + 0.5F, kVth), half, 1e-5F) << name;
        EXPECT_NEAR(s->calculate_scalar(kVth - 0.5F, kVth), half, 1e-5F) << name;
        constexpr int kSteps = 80000;
        constexpr float kDx = 0.01F;
        double area = 0.0;
        for (int i = -kSteps / 2; i <= kSteps / 2; ++i)
            area += static_cast<double>(
                        s->calculate_scalar(kVth + (static_cast<float>(i) * kDx), kVth)) *
                    static_cast<double>(kDx);
        EXPECT_NEAR(area, 2.0, 0.006) << name;
    }
}

TEST(DsnnNeuronOptions, UnknownValuesAreRefused)
{
    EXPECT_THROW((void) make_dsnn_lif({16, "soft", "exponential"}), std::invalid_argument);
    EXPECT_THROW((void) make_dsnn_lif({16, "zero", "boxcar"}), std::invalid_argument);
    EXPECT_THROW((void) make_dsnn_lif({0, "zero", "exponential"}), std::invalid_argument);
}

// The hidden embedding is what fc_out reads: logits = last_hidden * W + b, for both networks.
template <typename ModelT>
void expect_hidden_feeds_the_output(ModelT& m)
{
    EXPECT_THROW((void) m.last_hidden(), std::logic_error); // no forward yet
    const nn::Tensor y = m.forward(make_batch(5, 2.0f), false);
    const nn::Tensor& h = m.last_hidden();
    ASSERT_EQ(h.rows(), 5);
    ASSERT_EQ(h.cols(), kHidden);
    LinearImpl<nn::Backend> out(kHidden, kOut);
    std::map<std::string, nn::Tensor> weights;
    for (const auto& [key, value] : m.state_dict())
        if (key.rfind("fc_out.", 0) == 0) weights[key.substr(7)] = value;
    out.load_state_dict(weights);
    const nn::Tensor again = out.forward(h, false);
    for (nn::Index i = 0; i < y.rows(); ++i)
        for (nn::Index j = 0; j < y.cols(); ++j) EXPECT_NEAR(again.at(i, j), y.at(i, j), 1e-4F);
}

TEST(LastHiddenLayer, IsWhatTheOutputLayerReads)
{
    ThesisDsnnClassifier dsnn(
        kIn, kHidden, kOut, /*depth=*/3, 7u, std::nullopt, std::nullopt, record_neuron(), true);
    expect_hidden_feeds_the_output(dsnn);
    ThesisAnnClassifier ann(kIn, kHidden, kOut, /*depth=*/3, 7u, "relu", true);
    expect_hidden_feeds_the_output(ann);
}
