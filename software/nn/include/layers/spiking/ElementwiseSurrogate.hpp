#ifndef ELEMENTWISE_SURROGATE_HPP
#define ELEMENTWISE_SURROGATE_HPP

#include "layers/spiking/ISurrogateGradient.hpp"

/// A surrogate defined by its value at one membrane potential: the tensor form applies
/// calculate_scalar to every element, so a subclass writes its formula once.
class ElementwiseSurrogate : public ISurrogateGradient
{
   public:
    [[nodiscard]] auto calculate(const nn::Tensor& v_mem_pre_spike, float voltage_threshold) const
        -> nn::Tensor final
    {
        nn::Tensor result(v_mem_pre_spike.rows(), v_mem_pre_spike.cols());
        for (nn::Index i = 0; i < v_mem_pre_spike.rows(); ++i)
            for (nn::Index j = 0; j < v_mem_pre_spike.cols(); ++j)
                result.at(i, j) = calculate_scalar(v_mem_pre_spike.at(i, j), voltage_threshold);
        return result;
    }
};

#endif // ELEMENTWISE_SURROGATE_HPP
