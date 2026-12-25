// The activations a thesis profile can name for the non-spiking twin (training.activation).
#pragma once

#include <memory>
#include <stdexcept>
#include <string>

#include "Backend.hpp"
#include "layers/activations/LeakyReLU.hpp"
#include "layers/activations/ReLU.hpp"
#include "layers/activations/Tanh.hpp"
#include "layers/base/Module.hpp"

namespace thesis
{

/// The activation `name` stands for: "relu" (every run of record), "leaky_relu" (negative slope
/// 0.01, the ANN-AE's) or "tanh" (saturates, as the firing rate of a LIF neuron does).
inline auto make_activation(const std::string& name) -> std::shared_ptr<Module<nn::Backend>>
{
    if (name == "relu") return std::make_shared<ReLUImpl<nn::Backend>>();
    if (name == "leaky_relu") return std::make_shared<LeakyReLUImpl<nn::Backend>>(0.01F);
    if (name == "tanh") return std::make_shared<TanhImpl<nn::Backend>>();
    throw std::invalid_argument(
        "thesis: unknown activation \"" + name + "\"; use relu, leaky_relu or tanh");
}

} // namespace thesis
