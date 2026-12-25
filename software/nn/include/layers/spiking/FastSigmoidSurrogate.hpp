#ifndef FAST_SIGMOID_SURROGATE_HPP
#define FAST_SIGMOID_SURROGATE_HPP

#include <cmath>
#include <stdexcept>

#include "layers/spiking/ElementwiseSurrogate.hpp"

/// Derivative of the fast sigmoid x/(1+|x|): h(x) = 1/(slope*|x| + 1)^2, x = V - V_th ("SuperSpike"
/// in Zenke & Vogels 2021, sec. 4.4). Peak 1, area 2/slope.
class FastSigmoidSurrogate : public ElementwiseSurrogate
{
   public:
    explicit FastSigmoidSurrogate(float slope) : slope_(slope)
    {
        if (slope_ <= 0.0F) throw std::invalid_argument("FastSigmoidSurrogate: slope must be > 0");
    }

    [[nodiscard]] auto calculate_scalar(float v_mem_pre_spike, float voltage_threshold) const
        -> float override
    {
        const float d = (slope_ * std::abs(v_mem_pre_spike - voltage_threshold)) + 1.0F;
        return 1.0F / (d * d);
    }

   private:
    float slope_;
};

#endif // FAST_SIGMOID_SURROGATE_HPP
