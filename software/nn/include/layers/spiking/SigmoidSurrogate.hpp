#ifndef SIGMOID_SURROGATE_HPP
#define SIGMOID_SURROGATE_HPP

#include <cmath>
#include <stdexcept>

#include "layers/spiking/ElementwiseSurrogate.hpp"

/// Derivative of the sigmoid s(x) = 1/(1+exp(-slope*x)), x = V - V_th, scaled to peak 1:
/// h(x) = 4*s(x)*(1-s(x)). Zenke & Vogels 2021 (sec. 4.4) print s*(1-s), whose peak is 1/4; the
/// factor 4 keeps the height equal to the other shapes'. Area 4/slope.
class SigmoidSurrogate : public ElementwiseSurrogate
{
   public:
    explicit SigmoidSurrogate(float slope) : slope_(slope)
    {
        if (slope_ <= 0.0F) throw std::invalid_argument("SigmoidSurrogate: slope must be > 0");
    }

    [[nodiscard]] auto calculate_scalar(float v_mem_pre_spike, float voltage_threshold) const
        -> float override
    {
        const float s = 1.0F / (1.0F + std::exp(-slope_ * (v_mem_pre_spike - voltage_threshold)));
        return 4.0F * s * (1.0F - s);
    }

   private:
    float slope_;
};

#endif // SIGMOID_SURROGATE_HPP
