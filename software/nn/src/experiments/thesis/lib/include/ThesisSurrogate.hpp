// The surrogate gradients a thesis profile can name (training.surrogate for the DSNN,
// feature_extraction.autoencoder.surrogate for the SNN-AE).
#pragma once

#include <memory>
#include <stdexcept>
#include <string>

#include "layers/spiking/SurrogateGradient.hpp"

namespace thesis
{

/// The surrogate `name` stands for. The slopes give every shape height 1 at the threshold and area
/// 2 under the curve (SymPy: areas 2/k, 2/k, 4/k and 1/k), so switching the name changes the
/// shape and neither the height nor how much gradient a unit-wide spread of potentials lets
/// through. The exponential with slope 1 is the one every run of record used.
inline auto make_surrogate(const std::string& name) -> std::shared_ptr<ISurrogateGradient>
{
    if (name == "exponential") return std::make_shared<ExponentialSurrogate>(1.0F);
    if (name == "fast_sigmoid") return std::make_shared<FastSigmoidSurrogate>(1.0F);
    if (name == "sigmoid") return std::make_shared<SigmoidSurrogate>(2.0F);
    if (name == "piecewise_linear") return std::make_shared<PiecewiseLinearSurrogate>(0.5F);
    throw std::invalid_argument("thesis: unknown surrogate \"" + name +
                                "\"; use exponential, fast_sigmoid, sigmoid or piecewise_linear");
}

} // namespace thesis
