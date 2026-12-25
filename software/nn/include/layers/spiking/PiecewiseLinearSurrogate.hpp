#ifndef PIECEWISE_LINEAR_SURROGATE_HPP
#define PIECEWISE_LINEAR_SURROGATE_HPP

#include <algorithm>
#include <cmath>
#include <stdexcept>

#include "layers/spiking/ElementwiseSurrogate.hpp"

/// Triangle h(x) = max(0, 1 - slope*|x|), x = V - V_th (Esser et al. 2016; Bellec et al. 2018;
/// the third shape of Zenke & Vogels 2021, sec. 4.4). Peak 1, area 1/slope; zero beyond 1/slope.
class PiecewiseLinearSurrogate : public ElementwiseSurrogate
{
   public:
    explicit PiecewiseLinearSurrogate(float slope) : slope_(slope)
    {
        if (slope_ <= 0.0F)
            throw std::invalid_argument("PiecewiseLinearSurrogate: slope must be > 0");
    }

    [[nodiscard]] auto calculate_scalar(float v_mem_pre_spike, float voltage_threshold) const
        -> float override
    {
        return std::max(0.0F, 1.0F - (slope_ * std::abs(v_mem_pre_spike - voltage_threshold)));
    }

   private:
    float slope_;
};

#endif // PIECEWISE_LINEAR_SURROGATE_HPP
