#ifndef NN_MODELS_AUTOENCODER_AUTOENCODER_CONFIG_HPP
#define NN_MODELS_AUTOENCODER_AUTOENCODER_CONFIG_HPP

#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "layers/spiking/ISurrogateGradient.hpp"

namespace nn::models::autoencoder
{

/**
 * @file AutoencoderConfig.hpp
 * @brief Shared configuration struct for the core autoencoder models.
 *
 * Carries the layer sizes plus the information the modality-aware models need:
 * multimodal branch hints and architecture-family selection.
 */
enum class AutoencoderArchitecture
{
    Auto,
    ResidualDense,
    DualBranchFusion
};

struct AutoencoderConfig
{
    std::string loss_type = "mse"; ///< Reconstruction loss token used by training loop.

    int input_features = 128;     ///< Dimensionality of the raw input vector (modality-specific).
    int hidden_size = 64;         ///< Width of intermediate hidden layers.
    int latent_size = 32;         ///< Bottleneck dimensionality.
    int depth = 1;                ///< Number of hidden layers on each side (>=1).
    std::vector<int> layer_sizes; ///< Optional explicit hidden-layer widths (overrides
                                  ///< depth/hidden_size tapering).
    std::vector<std::string> encoder_layer_spec;        ///< Declarative encoder stages.
    std::vector<std::string> decoder_layer_spec;        ///< Declarative decoder stages.
    std::vector<std::string> branch_encoder_layer_spec; ///< Declarative branch encoder stages.
    std::vector<std::string> branch_decoder_layer_spec; ///< Declarative branch decoder stages.
    std::vector<std::string> fusion_encoder_layer_spec; ///< Declarative fusion encoder stages.
    std::vector<std::string> fusion_decoder_layer_spec; ///< Declarative fusion decoder stages.

    AutoencoderArchitecture architecture = AutoencoderArchitecture::Auto;
    int branch_hidden_size = 0; ///< Multimodal branch projection width. 0 = auto.
    int fusion_hidden_size = 0; ///< Shared fusion width. 0 = auto.
    int residual_blocks = 1;    ///< Residual blocks per dense stage where supported.

    // Optional modality split hints for multimodal models.
    int eeg_features = 0;
    int audio_features = 0;

    // SNN-specific parameters (ignored by ANN models).

    /// Number of time steps the spiking stack unrolls over (BPTT sequence length).
    ///
    /// The SNN autoencoders use `LifBPTT`, which consumes a TIME-MAJOR `(T*B, F)` tensor
    /// and unrolls the membrane simulation internally over `time_steps`, giving true
    /// temporal credit assignment. It REQUIRES `input.rows() % time_steps == 0` and
    /// throws otherwise — callers must supply time-major batches, there is no
    /// single-frame fallback. Distinct from `delta_t` below, which is the simulation
    /// step SIZE (`delta_t`, a float), not a count.
    ///
    /// **0 means UNSET and is not a usable value.** The SNN builders raise rather than
    /// assume 1, because `time_steps = 1` is a silent downgrade: LifBPTT would unroll a
    /// single step and behave exactly like the old single-step `Lif`, producing a model
    /// with no temporal credit assignment that still trains and reports a loss. Any
    /// spiking model must state its sequence length explicitly. Ignored by ANN models,
    /// which never construct a LifBPTT.
    int time_steps = 0;

    /// Simulation step SIZE (delta-t), i.e. how long ONE time step lasts. Feeds the
    /// membrane decay `beta = exp(-delta_t / (R*C))`. Distinct from `time_steps`, which
    /// is HOW MANY steps there are. Renamed from `time_step` because one letter of
    /// difference from `time_steps` was a standing source of confusion.
    float delta_t = 1.0F;
    float resistance = 1.0F;        ///< Membrane resistance.
    float capacitance = 1.0F;       ///< Membrane capacitance.
    float voltage_threshold = 1.0F; ///< Spiking Lif firing threshold (encoder). Lower it when
                                    ///< the input current is small (e.g. normalized spike frames)
                                    ///< so encoder neurons actually fire.

    /// What a spiking stage's membrane keeps after a spike: true = nothing (V <- 0), false =
    /// the excess over the threshold (V <- V - V_th). The readout stages never reset.
    bool reset_zero = true;

    /// Firing-rate regularization weight for the SNN encoder. 0 = disabled.
    /// Pushes each encoder Lif layer's mean firing rate into
    /// [firing_rate_min, firing_rate_max], preventing dead (rate->0, latent
    /// collapse) and bursting (rate->1) neurons. Mirrors the mechanism used by
    /// the dsnn classifier (Training::firing_rate_reg_lambda). Ignored by the
    /// ANN autoencoder (no spiking layers).
    float firing_rate_reg_lambda = 0.0F;
    float firing_rate_min = 0.05F; ///< Lower band edge (dead-neuron guard).
    float firing_rate_max = 0.80F; ///< Upper band edge (burst guard).

    /// Optional override for the spike-derivative surrogate every LifBPTT stage
    /// the SNN builders construct will use. nullptr (default) preserves each
    /// LifBPTT's own default (ExponentialSurrogate) — existing callers that never
    /// set this see no behavior change. Set explicitly to opt an experiment into
    /// a different surrogate (e.g. ArcTanSurrogate) without touching every other
    /// caller of these shared builders.
    std::shared_ptr<ISurrogateGradient> surrogate_gradient = nullptr;

    // Weight init of every Linear the builders make: "xavier" (uniform sqrt(6/(in+out))) or
    // "kaiming" (uniform sqrt(6/in), kaimingSNNInitializer). Empty (default) keeps each builder's
    // own: xavier in the ANN builders, kaiming in the SNN ones. Set it when an ANN and an SNN
    // must start from the same init (meeting01's matched ann-ae control): left empty, the two
    // differ in the initializer as well as the neuron.
    std::string initializer;

    // Initializer controls propagated from sampler options for reproducibility.
    std::optional<unsigned int> initializer_seed = std::nullopt;
    std::string initializer_sampler_type;

    /// Opt-in v2 seed rule: when true (and initializer_seed is set), every Linear layer built
    /// by the autoencoder gets its own seed via nn::seed::tagged_seed(Tag::Layer, seed, index),
    /// counting continuously across encoder and decoder. False (default) preserves prior behavior
    /// bit-for-bit (used by meeting01).
    bool mix_layer_seeds = false;
};
} // namespace nn::models::autoencoder

#endif // NN_MODELS_AUTOENCODER_AUTOENCODER_CONFIG_HPP
