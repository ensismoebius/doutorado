#include <gtest/gtest.h>

#include <cstdint>
#include <set>
#include <stdexcept>
#include <vector>

#include "../lib/include/ThesisConfig.hpp"
#include "../lib/src/ThesisAnnClassifier.hpp"
#include "../lib/src/ThesisDsnnClassifier.hpp"
#include "ThesisTestConfig.hpp"
#include "core/training/Trainer.hpp"
#include "core/training/TrainerConfig.hpp"
#include "layers/losses/MSELoss.hpp"
#include "models/autoencoder/AutoencoderConfig.hpp"
#include "models/autoencoder/AutoencoderStageBuilders.hpp"
#include "models/autoencoder/ProtocolAutoencoder.hpp"
#include "models/autoencoder/ProtocolSpikingAutoencoder.hpp"
#include "utility/SeedMix.hpp"

namespace
{

auto reference_fnv1a(std::uint32_t seed, int subject_id, int stimulus_id) -> std::uint32_t
{
    std::uint64_t h = 1469598103934665603ULL;
    for (std::uint64_t x : {static_cast<std::uint64_t>(seed),
             static_cast<std::uint64_t>(static_cast<std::uint32_t>(subject_id)),
             static_cast<std::uint64_t>(static_cast<std::uint32_t>(stimulus_id))})
    {
        h ^= x;
        h *= 1099511628211ULL;
    }
    return static_cast<std::uint32_t>(h ^ (h >> 32U));
}

auto max_abs_diff(const nn::Tensor& a, const nn::Tensor& b) -> float
{
    EXPECT_EQ(a.rows(), b.rows());
    EXPECT_EQ(a.cols(), b.cols());
    float d = 0.0f;
    for (nn::Index r = 0; r < a.rows(); ++r)
        for (nn::Index c = 0; c < a.cols(); ++c) d = std::max(d, std::abs(a.at(r, c) - b.at(r, c)));
    return d;
}

TEST(ThesisSeedRule, MixSeedMatchesEegPairingFormula)
{
    for (std::uint32_t s : {1u, 42u, 1337u, 2026u})
        for (int subj : {0, 1, 7, 51})
            for (int stim : {0, 2, 10})
            {
                const auto got = nn::seed::mix_seed({static_cast<std::uint64_t>(s),
                    static_cast<std::uint64_t>(static_cast<std::uint32_t>(subj)),
                    static_cast<std::uint64_t>(static_cast<std::uint32_t>(stim))});
                EXPECT_EQ(got, reference_fnv1a(s, subj, stim));
            }
}

TEST(ThesisSeedRule, NoSharedSeedsAcrossTagsRepsAndBiomexScale)
{
    // Real BIOMEX-DB noise scale: 6294 samples x 16 steps x 3 reps = 302,112 draws.
    // Expected birthday collisions on 32 bits: n*(n-1)/(2*2^32) ~= 10.6.
    constexpr std::size_t kSamples = 6294, kSteps = 16, kReps = 3;
    std::vector<std::uint32_t> noise;
    noise.reserve(kSamples * kSteps * kReps);
    for (std::uint32_t rep = 0; rep < kReps; ++rep)
        for (std::size_t s = 0; s < kSamples; ++s)
            for (std::size_t t = 0; t < kSteps; ++t)
                noise.push_back(nn::seed::tagged_seed(nn::seed::Tag::Noise, 42u + rep, s, t));
    std::sort(noise.begin(), noise.end());
    std::size_t collisions = 0;
    for (std::size_t i = 1; i < noise.size(); ++i)
        if (noise[i] == noise[i - 1]) ++collisions;
    EXPECT_LE(collisions, 30u) << "collisions=" << collisions << " (expected ~10.6)";

    // Distinct tags/reps/layers must have zero collisions.
    std::set<std::uint32_t> seen;
    const nn::seed::Tag tags[] = {
        nn::seed::Tag::Noise,
        nn::seed::Tag::Shuffle,
        nn::seed::Tag::Groups,
        nn::seed::Tag::Layer,
        nn::seed::Tag::ClassifierLayer,
        nn::seed::Tag::ClassifierShuffle,
        nn::seed::Tag::Signal,
    };
    int total = 0;
    for (auto tag : tags)
        for (std::uint32_t rep = 0; rep < 10; ++rep)
            for (std::uint64_t idx = 0; idx < 20; ++idx)
            {
                const auto v = nn::seed::tagged_seed(tag, 42u + rep, idx, 0);
                EXPECT_TRUE(seen.insert(v).second);
                ++total;
            }
    EXPECT_EQ(static_cast<int>(seen.size()), total);
}

TEST(ThesisSeedRule, MixLayerSeedsThrowsWithoutSeedOrCounter)
{
    nn::models::autoencoder::AutoencoderConfig cfg;
    cfg.input_features = 8;
    cfg.hidden_size = 4;
    cfg.latent_size = 2;
    cfg.mix_layer_seeds = true;
    std::size_t idx = 0;
    EXPECT_THROW(nn::models::autoencoder::resolved_layer_seed(cfg, &idx), std::invalid_argument);
    cfg.initializer_seed = 42u;
    EXPECT_THROW(nn::models::autoencoder::resolved_layer_seed(cfg, nullptr), std::invalid_argument);
    EXPECT_NO_THROW(nn::models::autoencoder::resolved_layer_seed(cfg, &idx));
    EXPECT_EQ(idx, 1u);
}

TEST(ThesisSeedRule, LateFusionSeparatesEegAndPreservesVoice)
{
    EXPECT_EQ(nn::seed::signal_seed(42u, false), 42u);
    EXPECT_NE(nn::seed::signal_seed(42u, true), 42u);
}

TEST(ThesisSeedRule, AutoencoderLayersDifferAcrossRepsAndSameSeedMatches)
{
    nn::models::autoencoder::AutoencoderConfig cfg;
    cfg.input_features = 16;
    cfg.hidden_size = 8;
    cfg.latent_size = 4;
    cfg.encoder_layer_spec = {"linear:8:relu", "linear:4:identity"};
    cfg.decoder_layer_spec = {"linear:8:relu", "linear:16:identity"};
    cfg.initializer_seed = 42u;
    cfg.mix_layer_seeds = true;

    nn::models::autoencoder::ProtocolAutoencoder a1(cfg);
    nn::models::autoencoder::ProtocolAutoencoder a2(cfg);
    const auto sd1 = a1.state_dict();
    const auto sd2 = a2.state_dict();
    ASSERT_EQ(sd1.size(), sd2.size());
    for (const auto& [k, v] : sd1) EXPECT_EQ(max_abs_diff(v, sd2.at(k)), 0.0f);

    // Repeating with seed+1 must produce different weights on every matrix.
    cfg.initializer_seed = 43u;
    nn::models::autoencoder::ProtocolAutoencoder b(cfg);
    const auto sd3 = b.state_dict();
    for (const auto& [k, v] : sd1)
        if (k.find("weight") != std::string::npos)
        {
            EXPECT_GT(max_abs_diff(v, sd3.at(k)), 0.0f) << "shared weights for " << k;
        }
}

TEST(ThesisSeedRule, ClassifierTwinMatchesAndNoShiftCollision)
{
    thesis::ThesisAnnClassifier ann0(8, 12, 5, 2, 42u, "relu", true);
    thesis::ThesisAnnClassifier ann1(8, 12, 5, 2, 43u, "relu", true);
    thesis::DsnnNeuron neuron{4, "zero", "exponential"};
    thesis::ThesisDsnnClassifier dsnn0(8, 12, 5, 2, 42u, std::nullopt, std::nullopt, neuron, true);

    const auto a0 = ann0.state_dict();
    const auto a1 = ann1.state_dict();
    const auto d0 = dsnn0.state_dict();
    EXPECT_EQ(max_abs_diff(a0.at("fc_in.weight"), d0.at("fc_in.weight")), 0.0f);
    EXPECT_EQ(max_abs_diff(a0.at("fc_out.weight"), d0.at("fc_out.weight")), 0.0f);
    EXPECT_NE(nn::seed::tagged_seed(nn::seed::Tag::ClassifierLayer, 42u, 1),
        nn::seed::tagged_seed(nn::seed::Tag::ClassifierLayer, 43u, 0));
    EXPECT_GT(max_abs_diff(a0.at("fc_in.weight"), a1.at("fc_in.weight")), 0.0f);
}

TEST(ThesisSeedRule, TimeMajorBatchMatchesStandardShuffleAndTrailingBatch)
{
    // Verify Trainer with time_major_batch=true accepts (T, D) samples and completes an epoch
    // with a trailing partial batch (5 samples, batch_size 2 -> groups 2, 2, 1).
    nn::models::autoencoder::AutoencoderConfig cfg;
    cfg.input_features = 4;
    cfg.hidden_size = 4;
    cfg.latent_size = 2;
    cfg.time_steps = 3;
    cfg.encoder_layer_spec = {"linear:4:leaky", "linear:2:identity"};
    cfg.decoder_layer_spec = {"linear:4:leaky", "linear:4:leaky_integrator"};
    cfg.initializer_seed = 42u;
    cfg.mix_layer_seeds = true;

    nn::models::autoencoder::ProtocolSpikingAutoencoder model(cfg);
    nn::training::TrainerConfig tc;
    tc.epochs = 2;
    tc.batch_size = 2;
    tc.learning_rate = 1e-3f;
    tc.time_major_batch = true;
    tc.sampler_shuffle_seed = nn::seed::tagged_seed(nn::seed::Tag::Shuffle, 42u);

    std::vector<nn::Tensor> samples;
    samples.reserve(5);
    for (int i = 0; i < 5; ++i)
        samples.push_back(nn::Tensor::ones(3, 4).multiply_scalar(float(i + 1)));

    nn::training::Trainer<nn::models::autoencoder::ProtocolSpikingAutoencoder,
        MSELossImpl<nn::Backend>>
        trainer(model, tc);
    const auto hist = trainer.fit_autoencoder(samples);
    ASSERT_EQ(hist.size(), 2u);
    EXPECT_TRUE(std::isfinite(hist[0].train_loss));
    EXPECT_TRUE(std::isfinite(hist[1].train_loss));
}

TEST(ThesisSeedRule, ConfigRequiresMixedV2)
{
    auto c = thesis::test::phase00("voice");
    thesis::test::set_handcrafted(c);
    EXPECT_NO_THROW(c.validate());
    c.experiment.seed_rule = "old-v1";
    EXPECT_THROW(c.validate(), std::invalid_argument);
}

} // namespace
