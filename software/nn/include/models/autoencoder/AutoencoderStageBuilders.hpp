/**
 * @file include/models/autoencoder/AutoencoderStageBuilders.hpp
 * @brief "Append one stage of layers to a builder" helpers used by the
 *        build_ann_encoder/build_ann_decoder/build_snn_encoder/build_snn_decoder
 *        entry points (extracted from AutoencoderBuilders.hpp).
 */

#ifndef NN_MODELS_AUTOENCODER_AUTOENCODER_STAGE_BUILDERS_HPP
#define NN_MODELS_AUTOENCODER_AUTOENCODER_STAGE_BUILDERS_HPP

#include <algorithm>
#include <stdexcept>
#include <string>
#include <vector>

#include "initializers/kaiming_snn.hpp"
#include "initializers/xavier.hpp"
#include "layers/Layers.hpp"
#include "models/autoencoder/AutoencoderConfig.hpp"
#include "utility/SeedMix.hpp"

namespace nn::models::autoencoder
{

using nn::LeakyReLU;
using nn::Lif;
using nn::LifBPTT;
using nn::LifIntegrator;
using nn::Linear;
using nn::ReLU;
using nn::ResidualBlock;
using nn::Sequential;
using nn::Tanh;
using nn::TimeMeanPool;

// Resolve the seed for one Linear layer. When cfg.mix_layer_seeds is enabled, missing seed
// or missing layer counter is a bug and throws rather than falling back to the old rule.
inline auto resolved_layer_seed(const AutoencoderConfig& cfg, std::size_t* layer_index)
    -> std::optional<unsigned int>
{
    if (!cfg.mix_layer_seeds) return cfg.initializer_seed;
    if (!cfg.initializer_seed.has_value())
        throw std::invalid_argument(
            "AutoencoderStageBuilders: mix_layer_seeds requires initializer_seed to be set");
    if (layer_index == nullptr)
        throw std::invalid_argument(
            "AutoencoderStageBuilders: mix_layer_seeds requires a non-null layer_index counter");
    return nn::seed::tagged_seed(
        nn::seed::Tag::Layer, static_cast<std::uint32_t>(*cfg.initializer_seed), (*layer_index)++);
}

// Initialise one Linear by cfg.initializer, or by `builder_default` when it is empty (the init
// that builder has always used, so an unset field changes nothing). An unknown token throws.
inline void initialize_linear(const AutoencoderConfig& cfg,
    const std::shared_ptr<Linear>& linear,
    const char* builder_default,
    std::size_t* layer_index = nullptr)
{
    const std::optional<unsigned int> seed = resolved_layer_seed(cfg, layer_index);

    const std::string kind = cfg.initializer.empty() ? builder_default : cfg.initializer;
    if (kind == "xavier")
    {
        xavierInitializer(linear->in_features,
            linear->out_features,
            linear->weight,
            linear->bias,
            seed,
            cfg.initializer_sampler_type);
        return;
    }
    if (kind == "kaiming")
    {
        kaimingSNNInitializer(linear, seed, cfg.initializer_sampler_type);
        return;
    }
    throw std::invalid_argument(
        "AutoencoderConfig::initializer must be \"xavier\" or \"kaiming\" "
        "(got \"" +
        kind + "\")");
}

inline void append_ann_activation(Sequential& seq, const std::string& activation_type)
{
    if (activation_type.empty())
    {
        return;
    }

    if (activation_type == "relu")
    {
        seq.add_module(std::make_shared<ReLU>());
        return;
    }
    if (activation_type == "leaky_relu")
    {
        seq.add_module(std::make_shared<LeakyReLU>());
        return;
    }
    if (activation_type == "leaky")
    {
        seq.add_module(std::make_shared<LeakyReLU>());
        return;
    }
    if (activation_type == "tanh")
    {
        seq.add_module(std::make_shared<nn::Tanh>());
        return;
    }
    if (activation_type == "identity")
    {
        return;
    }

    throw std::invalid_argument("Unsupported ANN activation type: " + activation_type);
}

// cfg.surrogate_gradient overrides the LifBPTT default (ExponentialSurrogate) when set;
// unset (nullptr, the common case) reproduces the exact prior behavior for every caller
// that never touches the field.
inline auto resolved_surrogate(const AutoencoderConfig& cfg) -> std::shared_ptr<ISurrogateGradient>
{
    return cfg.surrogate_gradient ? cfg.surrogate_gradient
                                  : std::make_shared<ExponentialSurrogate>();
}

// Reject an unset/invalid BPTT sequence length instead of assuming 1. Assuming 1 would
// silently turn LifBPTT into a single-step Lif — a model that trains, reports a loss,
// and has no temporal credit assignment whatsoever.
inline void require_time_steps(int time_steps)
{
    if (time_steps < 1)
        throw std::invalid_argument(
            "AutoencoderBuilders: AutoencoderConfig::time_steps is unset (" +
            std::to_string(time_steps) +
            "). A spiking autoencoder must declare its BPTT sequence length explicitly; "
            "defaulting it to 1 would silently build a single-step network with no "
            "temporal credit assignment. Set cfg.time_steps to the number of frames per "
            "sample.");
}

inline void append_snn_activation(
    const AutoencoderConfig& cfg, Sequential& seq, const std::string& activation_type)
{
    if (activation_type == "leaky")
    {
        require_time_steps(cfg.time_steps);
        seq.add_module(std::make_shared<LifBPTT>(cfg.time_steps,
            cfg.delta_t,
            cfg.resistance,
            cfg.capacitance,
            cfg.voltage_threshold,
            cfg.reset_zero,
            /*reset_potential=*/0.0F,
            /*readout_mode=*/false,
            resolved_surrogate(cfg)));
        return;
    }
    if (activation_type == "leaky_integrator")
    {
        // Readout (decoder) neuron: emits v_mem directly, no spike/reset. Same BPTT
        // unroll as the encoder so the whole stack shares one time axis.
        require_time_steps(cfg.time_steps);
        seq.add_module(std::make_shared<LifBPTT>(cfg.time_steps,
            cfg.delta_t,
            cfg.resistance,
            cfg.capacitance,
            /*voltage_threshold=*/1.0F,
            /*reset_zero=*/true,
            /*reset_potential=*/0.0F,
            /*readout_mode=*/true,
            resolved_surrogate(cfg)));
        return;
    }
    if (activation_type == "time_mean")
    {
        // Mean over the T steps of the time-major tensor: (T*B, F) -> (B, F). Every layer
        // after it runs once per sample, so none of them may be a LifBPTT (it would throw on
        // B rows that are not a multiple of T).
        require_time_steps(cfg.time_steps);
        seq.add_module(std::make_shared<TimeMeanPool>(cfg.time_steps));
        return;
    }
    if (activation_type == "identity")
    {
        return;
    }

    throw std::invalid_argument("Unsupported SNN activation type: " + activation_type);
}

inline void append_residual_blocks(Sequential& seq, int features, int repeat)
{
    for (int i = 0; i < repeat; ++i)
    {
        seq.add_module(std::make_shared<ResidualBlock>(features));
    }
}

inline void append_activation_by_mode(const AutoencoderConfig& cfg,
    Sequential& seq,
    const std::string& activation_type,
    bool snn_mode)
{
    if (activation_type.empty()) return;

    if (!snn_mode)
    {
        append_ann_activation(seq, activation_type);
        return;
    }

    if (activation_type == "leaky" || activation_type == "leaky_integrator" ||
        activation_type == "time_mean" || activation_type == "identity")
    {
        append_snn_activation(cfg, seq, activation_type);
        return;
    }

    append_ann_activation(seq, activation_type);
}

inline auto tapered_widths(const AutoencoderConfig& cfg, int base_hidden) -> std::vector<int>
{
    if (!cfg.layer_sizes.empty())
    {
        std::vector<int> widths;
        widths.reserve(cfg.layer_sizes.size());
        for (int w : cfg.layer_sizes)
        {
            if (w < 1)
            {
                throw std::invalid_argument(
                    "AutoencoderConfig::layer_sizes must contain positive values");
            }
            widths.push_back(w);
        }
        return widths;
    }

    if (cfg.depth < 1)
    {
        throw std::invalid_argument("AutoencoderConfig::depth must be >= 1");
    }

    std::vector<int> widths;
    widths.reserve(static_cast<std::size_t>(cfg.depth));

    int current = std::max(base_hidden, cfg.latent_size * 2);
    widths.push_back(current);
    for (int i = 1; i < cfg.depth; ++i)
    {
        current = std::max(cfg.latent_size * 2, current / 2);
        widths.push_back(current);
    }

    return widths;
}

inline auto resolved_branch_hidden_size(const AutoencoderConfig& cfg) -> int
{
    if (cfg.branch_hidden_size > 0)
    {
        return cfg.branch_hidden_size;
    }
    return std::max(cfg.hidden_size, cfg.latent_size * 2);
}

inline auto resolved_fusion_hidden_size(const AutoencoderConfig& cfg) -> int
{
    if (cfg.fusion_hidden_size > 0)
    {
        return cfg.fusion_hidden_size;
    }
    return std::max(cfg.hidden_size, cfg.latent_size * 3);
}

inline void append_ann_stage(Sequential& seq, int input_size, int output_size, int residual_blocks)
{
    auto linear = std::make_shared<Linear>(input_size, output_size);
    xavierInitializer(input_size, output_size, linear->weight, linear->bias, std::nullopt, "");
    seq.add_module(linear);
    seq.add_module(std::make_shared<ReLU>());
    for (int i = 0; i < residual_blocks; ++i)
    {
        seq.add_module(std::make_shared<ResidualBlock>(output_size));
    }
}

inline void append_ann_stage(const AutoencoderConfig& cfg,
    Sequential& seq,
    int input_size,
    int output_size,
    int residual_blocks,
    std::size_t* layer_index = nullptr)
{
    auto linear = std::make_shared<Linear>(input_size, output_size);
    const std::optional<unsigned int> seed = resolved_layer_seed(cfg, layer_index);
    xavierInitializer(
        input_size, output_size, linear->weight, linear->bias, seed, cfg.initializer_sampler_type);
    seq.add_module(linear);
    seq.add_module(std::make_shared<ReLU>());
    for (int i = 0; i < residual_blocks; ++i)
    {
        seq.add_module(std::make_shared<ResidualBlock>(output_size));
    }
}

inline void append_snn_stage(Sequential& seq,
    int input_size,
    int output_size,
    int time_steps,
    float delta_t,
    float resistance,
    float capacitance,
    bool readout)
{
    require_time_steps(time_steps);
    auto linear = std::make_shared<Linear>(input_size, output_size);
    kaimingSNNInitializer(linear, std::nullopt, "");
    seq.add_module(linear);
    if (readout)
    {
        seq.add_module(std::make_shared<LifBPTT>(time_steps,
            delta_t,
            resistance,
            capacitance,
            /*voltage_threshold=*/1.0F,
            /*reset_zero=*/true,
            /*reset_potential=*/0.0F,
            /*readout_mode=*/true));
    }
    else
    {
        seq.add_module(std::make_shared<LifBPTT>(time_steps, delta_t, resistance, capacitance));
    }
}

inline void append_snn_stage(const AutoencoderConfig& cfg,
    Sequential& seq,
    int input_size,
    int output_size,
    float delta_t,
    float resistance,
    float capacitance,
    bool readout,
    std::size_t* layer_index = nullptr)
{
    require_time_steps(cfg.time_steps);
    auto linear = std::make_shared<Linear>(input_size, output_size);
    initialize_linear(cfg, linear, "kaiming", layer_index);
    seq.add_module(linear);
    if (readout)
    {
        seq.add_module(std::make_shared<LifBPTT>(cfg.time_steps,
            delta_t,
            resistance,
            capacitance,
            /*voltage_threshold=*/1.0F,
            /*reset_zero=*/true,
            /*reset_potential=*/0.0F,
            /*readout_mode=*/true,
            resolved_surrogate(cfg)));
    }
    else
    {
        seq.add_module(std::make_shared<LifBPTT>(cfg.time_steps,
            delta_t,
            resistance,
            capacitance,
            /*voltage_threshold=*/1.0F,
            /*reset_zero=*/true,
            /*reset_potential=*/0.0F,
            /*readout_mode=*/false,
            resolved_surrogate(cfg)));
    }
}

} // namespace nn::models::autoencoder

#endif // NN_MODELS_AUTOENCODER_AUTOENCODER_STAGE_BUILDERS_HPP
