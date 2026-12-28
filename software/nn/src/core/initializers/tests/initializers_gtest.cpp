/**
 * @file initializers_gtest.cpp
 * @brief Unit tests for weight initialization helpers.
 */

#include <gtest/gtest.h>

#include <stdexcept>

#include "initializers/kaiming_snn.hpp"
#include "initializers/xavier.hpp"
#include "layers/Layers.hpp"
#include "tensor/Tensor.hpp"

using nn::Linear;

// Initializer: kaiming_snn
TEST(InitializerTest, KaimingSNN)
{
    auto layer = std::make_shared<Linear>(2, 4);
    kaimingSNNInitializer(layer, 42U);
    ASSERT_NE(layer->weight.sum(), 0.0F);
    ASSERT_NEAR(layer->bias.sum(), 0.0F, 1e-6F);
}

// Initializer: Xavier
TEST(InitializerTest, Xavier)
{
    nn::Tensor weights(4, 2);
    nn::Tensor bias(4, 1);
    xavierInitializer(2, 4, weights, bias);
    ASSERT_NE(weights.sum(), 0.0F);
    ASSERT_NEAR(bias.sum(), 0.0F, 1e-6F);
}

TEST(InitializerTest, XavierRefusesDimensionsItCannotFill)
{
    nn::Tensor weights(0, 0);
    nn::Tensor bias(0, 0);
    EXPECT_THROW(xavierInitializer(0, 0, weights, bias), std::invalid_argument);

    // Valid fans, but tensors of another shape: left as they were, they would be uninitialised
    // weights.
    nn::Tensor weights_empty(0, 2);
    nn::Tensor bias_empty(0, 1);
    EXPECT_THROW(xavierInitializer(2, 4, weights_empty, bias_empty), std::invalid_argument);
}

TEST(InitializerTest, XavierSeededSamplerMixingIsDeterministic)
{
    nn::Tensor w1(4, 2), b1(4, 1);
    nn::Tensor w2(4, 2), b2(4, 1);
    nn::Tensor w3(4, 2), b3(4, 1);

    xavierInitializer(2, 4, w1, b1, 123U, "samplerA");
    xavierInitializer(2, 4, w2, b2, 123U, "samplerA");
    xavierInitializer(2, 4, w3, b3, 123U, "samplerB");

    for (size_t r = 0; r < w1.rows(); ++r)
    {
        for (size_t c = 0; c < w1.cols(); ++c)
        {
            EXPECT_FLOAT_EQ(w1.at(r, c), w2.at(r, c));
        }
    }
    EXPECT_NE(w1.sum(), w3.sum());
}

TEST(InitializerTest, XavierRefusesABiasOfAnotherShapeAndChangesNothing)
{
    nn::Tensor weights(4, 2);
    nn::Tensor bias_wrong(4, 2); // expected shape is (out_features, 1)
    weights.fill(7.0F);
    bias_wrong.fill(9.0F);

    EXPECT_THROW(
        xavierInitializer(2, 4, weights, bias_wrong, 1U, "sampler"), std::invalid_argument);

    EXPECT_FLOAT_EQ(weights.at(0, 0), 7.0F);
    EXPECT_FLOAT_EQ(weights.at(3, 1), 7.0F);
    EXPECT_FLOAT_EQ(bias_wrong.at(0, 0), 9.0F);
    EXPECT_FLOAT_EQ(bias_wrong.at(3, 1), 9.0F);
}