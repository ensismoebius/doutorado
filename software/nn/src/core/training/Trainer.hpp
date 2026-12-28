/**
 * @file Trainer.hpp
 * @brief Generic training loop for any nn::Module model with pluggable loss and callbacks.
 *
 * Template parameters:
 *   - ModelType : any class with forward(Tensor, bool) → Tensor, backward(Tensor),
 *                 params() → span<Tensor*>. reset_state() called if present.
 *   - LossType  : any class with set_target(Tensor), forward(Tensor, bool) → Tensor,
 *                 backward(Tensor) → Tensor. Default: MSELossImpl<nn::Backend>.
 *
 * All console output goes through ITrainingCallback — Trainer itself has no cout.
 * Add a ProgressCallback or LogCallback to restore visible training output.
 *
 * Bugs fixed vs prior implementation:
 *   1. zero_grad now called BEFORE forward (was after).
 *   2. Single forward+loss pass (was double forward).
 *   3. Loss type is a template parameter (was hardcoded MSE).
 *   4. snn_lr_scale is applied ONLY to size()==1 params (R, C, V_th), via
 *      Optimizer::attach_with_scales. It was previously filled uniformly across every
 *      parameter, which silently turned it into a global 10x lr throttle on the whole
 *      network rather than a per-group rate (.wiki/Guides/Engineering-Fixes-Log.md D3). NOTE: an
 * earlier revision of this list claimed this line merely "wired snn_lr_scale (was silently
 * ignored)" -- that was itself misleading, since the wiring existed but was wrong.
 *   5. fit_supervised_generic batch loss: output re-run per sample (shape mismatch fixed).
 *   6. EpochResult.mean_spike_rate / sops populated when LossType exposes last_mean_rate().
 *   7. No cout inside Trainer — output is callback responsibility.
 *   8. The optimizer is built by OptimizerFactory from cfg.optimizer_type and held as
 *      unique_ptr<Optimizer>, rather than being hard-coded to Adam
 * (.wiki/Guides/Engineering-Fixes-Log.md D5).
 */
#ifndef NN_TRAINING_TRAINER_HPP
#define NN_TRAINING_TRAINER_HPP

#include <algorithm>
#include <chrono>
#include <functional>
#include <limits>
#include <memory>
#include <numeric>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "Backend.hpp"
#include "core/training/EpochResult.hpp"
#include "core/training/TrainerConfig.hpp"
#include "layers/losses/MSELoss.hpp"
#include "optimizers/Optimizer.hpp"
#include "optimizers/OptimizerEvalScope.hpp"
#include "optimizers/OptimizerFactory.hpp"
#include "tensor/Tensor.hpp"
#include "training/ITrainingCallback.hpp"
#include "utility/GradClip.hpp"
#include "utility/ModelEvalScope.hpp"

namespace nn::training
{

namespace detail
{
// Detect last_mean_rate() on LossType at compile time.
template <typename T, typename = void>
struct has_last_mean_rate : std::false_type
{
};
template <typename T>
struct has_last_mean_rate<T, std::void_t<decltype(std::declval<T>().last_mean_rate())>>
    : std::true_type
{
};

// Detect reset_state() on ModelType at compile time.
template <typename T, typename = void>
struct has_reset_state : std::false_type
{
};
template <typename T>
struct has_reset_state<T, std::void_t<decltype(std::declval<T>().reset_state())>> : std::true_type
{
};

// Detect model-side firing-rate / synaptic-op probes at compile time. A spiking
// model whose loss is not spike-based (e.g. the DSNN classifier under
// cross-entropy) exposes these so the Trainer can still record SNN diagnostics.
template <typename T, typename = void>
struct has_mean_spike_rate : std::false_type
{
};
template <typename T>
struct has_mean_spike_rate<T, std::void_t<decltype(std::declval<T>().mean_spike_rate())>>
    : std::true_type
{
};

template <typename T, typename = void>
struct has_sops : std::false_type
{
};
template <typename T>
struct has_sops<T, std::void_t<decltype(std::declval<T>().sops())>> : std::true_type
{
};

// Detect set_mask(Tensor) on LossType at compile time — gates fit_supervised_masked() via
// static_assert so an unsupported LossType fails to compile there, rather than silently
// training as if the mask were never set.
template <typename T, typename Tensor, typename = void>
struct has_set_mask : std::false_type
{
};
template <typename T, typename Tensor>
struct has_set_mask<T,
    Tensor,
    std::void_t<decltype(std::declval<T>().set_mask(std::declval<Tensor>()))>> : std::true_type
{
};
} // namespace detail

template <typename ModelType, typename LossType = MSELossImpl<nn::Backend>>
class Trainer
{
   public:
    using Tensor = typename ModelType::Tensor;
    using Sample = Tensor;
    using SamplePair = std::pair<Tensor, Tensor>;
    // (input, target, mask) — mask is elementwise, same shape as target; see
    // fit_supervised_masked() and MSELossImpl::set_mask().
    using SampleTriple = std::tuple<Tensor, Tensor, Tensor>;
    using SampleTransform = std::function<Tensor(const Tensor&, std::size_t)>;

    explicit Trainer(ModelType& model, const TrainerConfig& cfg) : Trainer(model, cfg, LossType{})
    {
    }

    explicit Trainer(ModelType& model, const TrainerConfig& cfg, const LossType& loss)
        : model_(model),
          cfg_(cfg),
          loss_(loss),
          optimizer_(nn::optimizers::OptimizerFactory::create(cfg.optimizer_type,
              cfg.learning_rate,
              cfg.optimizer_momentum,
              cfg.adam_beta1,
              cfg.adam_beta2,
              cfg.adam_epsilon))
    {
        optimizer_->weight_decay = cfg_.weight_decay; // decoupled L2, 0 = off
        if (cfg_.snn_lr_scale != 1.0F)
        {
            // snn_lr_scale must only reduce the lr of SNN biophysical scalars
            // (R, C, V_th — always constructed as 1x1 tensors, see LifImpl/LifBPTTImpl),
            // not every parameter. A uniform fill here silently turned this into a
            // global lr multiplier for the whole model (.wiki/Guides/Engineering-Fixes-Log.md D3).
            auto params = model_.params();
            std::vector<float> scales(params.size(), 1.0F);
            for (std::size_t i = 0; i < params.size(); ++i)
                if (params[i]->size() == 1) scales[i] = cfg_.snn_lr_scale;
            optimizer_->attach_with_scales(params, scales);
        }
        else
        {
            optimizer_->attach(model_.params());
        }
        if (cfg_.lr_warmup_steps < 0)
            throw std::invalid_argument("Trainer: lr_warmup_steps must be >= 0 (got " +
                                        std::to_string(cfg_.lr_warmup_steps) +
                                        "); 0 turns the warm-up off");
        // Fails here, before any training, for an optimizer whose rate cannot be scheduled.
        if (cfg_.lr_warmup_steps > 0) optimizer_->set_learning_rate(cfg_.learning_rate);
    }

    void add_callback(std::shared_ptr<ITrainingCallback> cb)
    {
        callbacks_.push_back(std::move(cb));
    }

    void set_sample_transform(SampleTransform fn)
    {
        sample_transform_ = std::move(fn);
    }

    auto fit_autoencoder(const std::vector<Sample>& train_samples,
        const std::vector<Sample>& val_samples = {}) -> std::vector<EpochResult>
    {
        return fit_loop(train_samples, val_samples, true);
    }

    auto fit_supervised(const std::vector<SamplePair>& train_pairs,
        const std::vector<SamplePair>& val_pairs = {}) -> std::vector<EpochResult>
    {
        std::vector<Sample> train_inputs, train_targets, val_inputs, val_targets;
        for (const auto& [i, t] : train_pairs)
        {
            train_inputs.push_back(i);
            train_targets.push_back(t);
        }
        for (const auto& [i, t] : val_pairs)
        {
            val_inputs.push_back(i);
            val_targets.push_back(t);
        }
        return fit_loop_supervised(train_inputs, train_targets, val_inputs, val_targets);
    }

    // Same as fit_supervised(), but each sample additionally carries an elementwise mask
    // (same shape as its target) that LossType applies via set_mask() before every
    // forward/backward — see MSELossImpl::set_mask() and meeting01::make_activity_mask().
    // A LossType without set_mask(Tensor) fails to COMPILE here rather than silently
    // ignoring the mask — see detail::has_set_mask.
    auto fit_supervised_masked(const std::vector<SampleTriple>& train_triples,
        const std::vector<SampleTriple>& val_triples = {}) -> std::vector<EpochResult>
    {
        static_assert(detail::has_set_mask<LossType, Tensor>::value,
            "Trainer::fit_supervised_masked requires a LossType with set_mask(Tensor) — "
            "MSELossImpl has it; a LossType without it would silently train unmasked.");

        std::vector<Sample> train_inputs, train_targets, train_masks;
        std::vector<Sample> val_inputs, val_targets, val_masks;
        for (const auto& [i, t, msk] : train_triples)
        {
            train_inputs.push_back(i);
            train_targets.push_back(t);
            train_masks.push_back(msk);
        }
        for (const auto& [i, t, msk] : val_triples)
        {
            val_inputs.push_back(i);
            val_targets.push_back(t);
            val_masks.push_back(msk);
        }
        return fit_loop_supervised_masked(
            train_inputs, train_targets, train_masks, val_inputs, val_targets, val_masks);
    }

    const TrainerConfig& config() const
    {
        return cfg_;
    }

   private:
    ModelType& model_;
    TrainerConfig cfg_;
    LossType loss_;
    // Held polymorphically (built by OptimizerFactory from cfg_.optimizer_type) so the
    // training loop is not hard-wired to one optimizer. Never null: the factory either
    // returns an instance or throws on an unknown type.
    std::unique_ptr<::Optimizer> optimizer_;
    SampleTransform sample_transform_;
    std::vector<std::shared_ptr<ITrainingCallback>> callbacks_;

    // --- callback helpers ---

    // Optimizer steps taken in the current fit (the warm-up's clock; reset by each fit loop).
    long long lr_schedule_step_ = 0;

    // Sets the rate of the step about to be taken (TrainerConfig::lr_warmup_steps); no-op
    // when the warm-up is off.
    void apply_lr_schedule()
    {
        if (cfg_.lr_warmup_steps <= 0) return;
        ++lr_schedule_step_;
        const double frac = std::min(1.0,
            static_cast<double>(lr_schedule_step_) / static_cast<double>(cfg_.lr_warmup_steps));
        optimizer_->set_learning_rate(static_cast<float>(cfg_.learning_rate * frac));
    }

    void cb_train_begin(int total_epochs)
    {
        for (auto& cb : callbacks_) cb->on_train_begin(total_epochs);
    }

    void cb_train_end(const std::vector<EpochResult>& hist)
    {
        for (auto& cb : callbacks_) cb->on_train_end(hist);
    }

    void cb_epoch_begin(const TrainingState& s)
    {
        for (auto& cb : callbacks_) cb->on_epoch_begin(s);
    }

    void cb_epoch_end(const TrainingState& s, const EpochResult& r)
    {
        for (auto& cb : callbacks_) cb->on_epoch_end(s, r);
    }

    void cb_batch_begin(const TrainingState& s)
    {
        for (auto& cb : callbacks_) cb->on_batch_begin(s);
    }

    void cb_batch_progress(const TrainingState& s)
    {
        for (auto& cb : callbacks_) cb->on_batch_progress(s);
    }

    void cb_batch_end(const TrainingState& s)
    {
        for (auto& cb : callbacks_) cb->on_batch_end(s);
    }

    bool cb_should_stop() const
    {
        for (const auto& cb : callbacks_)
            if (cb->should_stop()) return true;
        return false;
    }

    // --- gradient clipping ---

    static void clip_grad_norm(std::span<Tensor*> params, float max_norm)
    {
        nn::utils::clip_grad_norm(params, max_norm);
    }

    // --- apply optional sample transform ---

    auto transform(const Tensor& s, std::size_t idx) const -> Tensor
    {
        return sample_transform_ ? sample_transform_(s, idx) : s;
    }

    /// Stacks per-sample tensors into one batch in TIME-MAJOR order: a sample of shape
    /// (T, F) contributes row `t*B + b`, giving a (T*B, F) batch — the layout `LifBPTT`
    /// and the spike losses require. Single-row samples (T == 1) reduce to the plain
    /// (B, F) stacking this replaced, so non-temporal models are unaffected.
    /// @throws std::invalid_argument if the samples disagree on shape.
    static auto stack_time_major(const std::vector<Tensor>& parts) -> Tensor
    {
        const auto B = static_cast<nn::Index>(parts.size());
        const nn::Index T = parts.front().rows();
        const nn::Index F = parts.front().cols();

        Tensor out = Tensor::zeros(T * B, F);
        for (nn::Index b = 0; b < B; ++b)
        {
            const Tensor& p = parts[static_cast<std::size_t>(b)];
            if (p.rows() != T || p.cols() != F)
            {
                throw std::invalid_argument("Trainer: batch samples disagree on shape (expected " +
                                            std::to_string(T) + "x" + std::to_string(F) + ", got " +
                                            std::to_string(p.rows()) + "x" +
                                            std::to_string(p.cols()) + ")");
            }
            for (nn::Index t = 0; t < T; ++t)
                for (nn::Index f = 0; f < F; ++f) out.at(t * B + b, f) = p.at(t, f);
        }
        return out;
    }

    // --- stateful-model hygiene ---

    /// Clears persistent per-sequence state (LIF `v_mem`, LSTM hidden/cell) before a
    /// batch is pushed through. Batches are independent sequences, so without this the
    /// previous batch's membrane leaks into this one: `LifBPTT` only re-zeroes `v_mem`
    /// when the tensor SHAPE changes, and the shape is constant across a whole epoch.
    /// Evaluation paths already reset explicitly, so skipping it here also made training
    /// and evaluation run under different regimes.
    void reset_model_state()
    {
        if constexpr (detail::has_reset_state<ModelType>::value)
        {
            model_.reset_state();
        }
    }

    // --- batch utilities ---

    static auto create_batch(const std::vector<Sample>& samples, std::size_t start, std::size_t end)
        -> Tensor
    {
        if (end - start == 1) return samples[start];

        const auto& shape = samples[start].get_shape();
        const std::size_t B = end - start;

        if (shape.size() == 2)
        {
            const std::size_t R = shape[0], C = shape[1];
            // Row-vector samples (1, C) stack into a 2D (B, C) batch — the natural
            // dense/SNN layout. Stacking into (B, 1, C) breaks stateful layers whose
            // membrane state is 2D (e.g. Lif). Only genuine 2D samples (R > 1, e.g.
            // images) need a (B, R, C) 3D batch.
            if (R == 1)
            {
                Tensor batch(static_cast<nn::Index>(B), static_cast<nn::Index>(C));
                for (std::size_t i = start; i < end; ++i)
                    for (std::size_t j = 0; j < C; ++j)
                        batch.at(static_cast<nn::Index>(i - start), static_cast<nn::Index>(j)) =
                            samples[i].at(static_cast<nn::Index>(j));
                return batch;
            }
            Tensor batch(std::vector<nn::Index>{
                static_cast<nn::Index>(B), static_cast<nn::Index>(R), static_cast<nn::Index>(C)});
            for (std::size_t i = start; i < end; ++i)
                for (std::size_t j = 0; j < R * C; ++j)
                    batch.at(static_cast<nn::Index>((i - start) * R * C + j)) =
                        samples[i].at(static_cast<nn::Index>(j));
            return batch;
        }
        if (shape.size() == 1)
        {
            const std::size_t F = shape[0];
            Tensor batch(B, F);
            for (std::size_t i = start; i < end; ++i)
                for (std::size_t j = 0; j < F; ++j) batch.at(i - start, j) = samples[i].at(j);
            return batch;
        }
        return samples[start];
    }

    // --- populate SNN energy fields if LossType supports it ---

    void maybe_populate_snn_fields(EpochResult& result)
    {
        // Prefer the loss's rate (spike-loss training); otherwise fall back to a
        // model-side probe (spiking model trained under a non-spike loss).
        if constexpr (detail::has_last_mean_rate<LossType>::value)
            result.mean_spike_rate = loss_.last_mean_rate();
        else if constexpr (detail::has_mean_spike_rate<ModelType>::value)
            result.mean_spike_rate = model_.mean_spike_rate();

        if constexpr (detail::has_sops<ModelType>::value) result.sops = model_.sops();
    }

    // --- main autoencoder loop ---

    auto fit_loop(const std::vector<Sample>& train_samples,
        const std::vector<Sample>& val_samples,
        bool /*autoencoder_mode*/) -> std::vector<EpochResult>
    {
        const int N = static_cast<int>(train_samples.size());
        const int batches_per_epoch = (N + cfg_.batch_size - 1) / cfg_.batch_size;

        std::vector<EpochResult> history;
        history.reserve(static_cast<std::size_t>(cfg_.epochs));

        std::vector<std::size_t> indices(train_samples.size());
        std::iota(indices.begin(), indices.end(), 0u);
        std::mt19937 rng(cfg_.sampler_shuffle_seed);

        lr_schedule_step_ = 0;

        cb_train_begin(cfg_.epochs);

        for (int epoch = 1; epoch <= cfg_.epochs; ++epoch)
        {
            const auto t_start = std::chrono::steady_clock::now();

            TrainingState state;
            state.epoch = epoch;
            state.total_epochs = cfg_.epochs;
            state.total_batches = batches_per_epoch;
            cb_epoch_begin(state);

            std::shuffle(indices.begin(), indices.end(), rng);

            float train_loss_sum = 0.0F;
            int n_train = 0;
            int batch_idx = 0;

            std::size_t batch_start = 0;
            while (batch_start < train_samples.size())
            {
                const std::size_t batch_end = std::min(
                    batch_start + static_cast<std::size_t>(cfg_.batch_size), train_samples.size());

                state.batch = ++batch_idx;
                state.batch_progress = 0.0F;
                state.batch_loss = 0.0F;
                cb_batch_begin(state);

                // Build batch (with optional per-sample transform)
                std::vector<Sample> batch_samples;
                batch_samples.reserve(batch_end - batch_start);
                const std::size_t batch_sample_count = batch_end - batch_start;
                for (std::size_t k = batch_start; k < batch_end; ++k)
                {
                    batch_samples.push_back(transform(train_samples[indices[k]], indices[k]));
                    const float sample_fraction =
                        static_cast<float>((k - batch_start) + 1) /
                        static_cast<float>(std::max<std::size_t>(batch_sample_count, 1));
                    state.batch_progress = 0.35F * sample_fraction;
                    cb_batch_progress(state);
                }

                Tensor batch = cfg_.time_major_batch
                                   ? stack_time_major(batch_samples)
                                   : create_batch(batch_samples, 0, batch_samples.size());
                state.batch_progress = 0.45F;
                cb_batch_progress(state);

                float loss_val = 0.0F;
                {
                    // zero_grad BEFORE forward (bug 1 fix)
                    optimizer_->zero_grad(model_.params());

                    // Single forward+loss+backward (bug 2 fix)
                    reset_model_state();
                    Tensor output = model_.forward(batch, true);
                    state.batch_progress = 0.65F;
                    cb_batch_progress(state);
                    loss_.set_target(batch); // autoencoder: target = input
                    Tensor loss_tensor = loss_.forward(output, true);
                    loss_val = loss_tensor.at(0, 0);
                    state.batch_loss = loss_val;
                    state.batch_progress = 0.75F;
                    cb_batch_progress(state);

                    Tensor d_out = loss_.backward(output);
                    model_.backward(d_out);

                    state.batch_progress = 0.9F;
                    cb_batch_progress(state);

                    if (cfg_.grad_clip_norm > 0.0F)
                        clip_grad_norm(model_.params(), cfg_.grad_clip_norm);

                    apply_lr_schedule();

                    optimizer_->step(model_.params());
                } // BatchScope destructs here: single clFinish per batch

                const int bs = static_cast<int>(batch_end - batch_start);
                train_loss_sum += loss_val * static_cast<float>(bs);
                n_train += bs;

                state.batch_progress = 1.0F;
                cb_batch_end(state);

                batch_start = batch_end;
            }

            const float avg_train_loss =
                (n_train > 0) ? train_loss_sum / static_cast<float>(n_train) : 0.0F;

            // Validation
            float avg_val_loss = std::numeric_limits<float>::quiet_NaN();
            if (!val_samples.empty())
            {
                // Schedule-free optimizers train at an extrapolated iterate but converge at
                // an averaged one; this exposes the averaged iterate for the duration of the
                // validation pass. No-op for every other optimizer (see Optimizer.hpp).
                OptimizerEvalScope _eval_scope(*optimizer_);
                ModelEvalScope _model_eval_scope(model_);

                float val_sum = 0.0F;
                int n_val = 0;

                std::size_t val_start = 0;
                while (val_start < val_samples.size())
                {
                    const std::size_t val_end = std::min(
                        val_start + static_cast<std::size_t>(cfg_.batch_size), val_samples.size());

                    std::vector<Sample> vbatch_samples;
                    vbatch_samples.reserve(val_end - val_start);
                    for (std::size_t k = val_start; k < val_end; ++k)
                        vbatch_samples.push_back(transform(val_samples[k], k));

                    Tensor vbatch = create_batch(vbatch_samples, 0, vbatch_samples.size());

                    reset_model_state();
                    Tensor vout = model_.forward(vbatch, false);
                    loss_.set_target(vbatch);
                    Tensor vloss_t = loss_.forward(vout, false);
                    const float vloss = vloss_t.at(0, 0);

                    const int vbs = static_cast<int>(val_end - val_start);
                    val_sum += vloss * static_cast<float>(vbs);
                    n_val += vbs;

                    val_start = val_end;
                }
                avg_val_loss = val_sum / static_cast<float>(n_val);
            }

            const auto t_end = std::chrono::steady_clock::now();
            const float ms = std::chrono::duration<float, std::milli>(t_end - t_start).count();

            EpochResult result{epoch, avg_train_loss, avg_val_loss, ms};
            maybe_populate_snn_fields(result); // bug 6 fix

            state.last_epoch_result = &result;
            cb_epoch_end(state, result);
            history.push_back(result);

            if (cb_should_stop()) break;
        }

        cb_train_end(history);
        return history;
    }

    // --- supervised loop (input != target) ---

    auto fit_loop_supervised(const std::vector<Sample>& train_inputs,
        const std::vector<Sample>& train_targets,
        const std::vector<Sample>& val_inputs,
        const std::vector<Sample>& val_targets) -> std::vector<EpochResult>
    {
        const int N = static_cast<int>(train_inputs.size());
        const int batches_per_epoch = (N + cfg_.batch_size - 1) / cfg_.batch_size;

        std::vector<EpochResult> history;
        history.reserve(static_cast<std::size_t>(cfg_.epochs));

        std::vector<std::size_t> indices(train_inputs.size());
        std::iota(indices.begin(), indices.end(), 0u);
        std::mt19937 rng(cfg_.sampler_shuffle_seed);

        lr_schedule_step_ = 0;

        cb_train_begin(cfg_.epochs);

        for (int epoch = 1; epoch <= cfg_.epochs; ++epoch)
        {
            const auto t_start = std::chrono::steady_clock::now();

            TrainingState state;
            state.epoch = epoch;
            state.total_epochs = cfg_.epochs;
            state.total_batches = batches_per_epoch;
            cb_epoch_begin(state);

            std::shuffle(indices.begin(), indices.end(), rng);

            float train_loss_sum = 0.0F;
            int n_train = 0;
            int batch_idx = 0;

            std::size_t batch_start = 0;
            while (batch_start < train_inputs.size())
            {
                const std::size_t batch_end = std::min(
                    batch_start + static_cast<std::size_t>(cfg_.batch_size), train_inputs.size());

                state.batch = ++batch_idx;
                state.batch_progress = 0.0F;
                state.batch_loss = 0.0F;
                cb_batch_begin(state);

                // True-batch forward: stack samples into (B, D) then one fwd+bwd per batch.
                float batch_loss_sum = 0.0F;
                const std::size_t batch_sample_count = batch_end - batch_start;

                {
                    optimizer_->zero_grad(model_.params()); // zero BEFORE forward

                    const auto B = static_cast<nn::Index>(batch_sample_count);
                    std::vector<Tensor> inp_parts;
                    std::vector<Tensor> tgt_parts;
                    inp_parts.reserve(batch_sample_count);
                    tgt_parts.reserve(batch_sample_count);
                    for (std::size_t k = batch_start; k < batch_end; ++k)
                    {
                        const std::size_t idx = indices[k];
                        inp_parts.push_back(transform(train_inputs[idx], idx));
                        tgt_parts.push_back(train_targets[idx]);
                    }

                    Tensor batch_inp = stack_time_major(inp_parts);
                    Tensor batch_tgt = stack_time_major(tgt_parts);

                    state.batch_progress = 0.3F;
                    cb_batch_progress(state);

                    reset_model_state();
                    Tensor output = model_.forward(batch_inp, true);
                    state.batch_progress = 0.6F;
                    cb_batch_progress(state);

                    loss_.set_target(batch_tgt);
                    Tensor loss_t = loss_.forward(output, true);
                    batch_loss_sum = loss_t.at(0, 0) * static_cast<float>(B);
                    state.batch_loss = loss_t.at(0, 0);
                    state.batch_progress = 0.75F;
                    cb_batch_progress(state);

                    Tensor d_out = loss_.backward(output);
                    model_.backward(d_out);
                    state.batch_progress = 0.9F;
                    cb_batch_progress(state);

                    if (cfg_.grad_clip_norm > 0.0F)
                        clip_grad_norm(model_.params(), cfg_.grad_clip_norm);

                    state.batch_progress = 0.92F;
                    cb_batch_progress(state);

                    apply_lr_schedule();

                    optimizer_->step(model_.params());
                } // BatchScope destructs here: single clFinish per mini-batch

                const int bs = static_cast<int>(batch_end - batch_start);
                const float avg_batch_loss = batch_loss_sum / static_cast<float>(bs);
                train_loss_sum += avg_batch_loss * static_cast<float>(bs);
                n_train += bs;

                state.batch_loss = avg_batch_loss;
                state.batch_progress = 1.0F;
                cb_batch_end(state);

                batch_start = batch_end;
            }

            const float avg_train_loss =
                (n_train > 0) ? train_loss_sum / static_cast<float>(n_train) : 0.0F;

            // Validation — chunked into cfg_.batch_size-sized groups, mirroring the
            // training loop above exactly. A single stack_time_major() over the WHOLE
            // val set (the previous behaviour here) is only correct when the model
            // itself unstacks a (T*B, F) batch back into B independent length-T
            // sequences, which time-major SNN/LifBPTT models do via their own
            // time_steps config. A frame-consuming sequence autoencoder (LSTM-AE/
            // GRU-AE/Transformer-AE) has no such B: it treats every input row as one
            // more step of ONE sequence, so stacking 10 val samples produced one
            // 10x-too-long pseudo-sequence — wrong for LSTM/GRU (silently: they infer
            // seq_len dynamically) and a hard crash for TransformerAutoencoder (whose
            // positional-encoding buffer is fixed-size). Chunking by cfg_.batch_size
            // reproduces the old single-batch behaviour whenever batch_size is already
            // >= the val set size (the SNN case, unaffected), and validates one true
            // sequence at a time when batch_size == 1 (the AE case, now correct).
            float avg_val_loss = std::numeric_limits<float>::quiet_NaN();
            if (!val_inputs.empty())
            {
                OptimizerEvalScope _eval_scope(*optimizer_);
                ModelEvalScope _model_eval_scope(model_);

                float val_loss_sum = 0.0F;
                int n_val = 0;
                std::size_t vstart = 0;
                while (vstart < val_inputs.size())
                {
                    const std::size_t vend = std::min(
                        vstart + static_cast<std::size_t>(cfg_.batch_size), val_inputs.size());
                    const std::vector<Tensor> vinp_parts(
                        val_inputs.begin() + static_cast<std::ptrdiff_t>(vstart),
                        val_inputs.begin() + static_cast<std::ptrdiff_t>(vend));
                    const std::vector<Tensor> vtgt_parts(
                        val_targets.begin() + static_cast<std::ptrdiff_t>(vstart),
                        val_targets.begin() + static_cast<std::ptrdiff_t>(vend));

                    Tensor val_inp = stack_time_major(vinp_parts);
                    Tensor val_tgt = stack_time_major(vtgt_parts);

                    reset_model_state();
                    Tensor vout = model_.forward(val_inp, false);
                    loss_.set_target(val_tgt);
                    Tensor vloss_t = loss_.forward(vout, false);

                    const int vbs = static_cast<int>(vend - vstart);
                    val_loss_sum += vloss_t.at(0, 0) * static_cast<float>(vbs);
                    n_val += vbs;
                    vstart = vend;
                }
                avg_val_loss = (n_val > 0) ? val_loss_sum / static_cast<float>(n_val)
                                           : std::numeric_limits<float>::quiet_NaN();
            }

            const auto t_end = std::chrono::steady_clock::now();
            const float ms = std::chrono::duration<float, std::milli>(t_end - t_start).count();

            EpochResult result{epoch, avg_train_loss, avg_val_loss, ms};
            maybe_populate_snn_fields(result);

            state.last_epoch_result = &result;
            cb_epoch_end(state, result);
            history.push_back(result);

            if (cb_should_stop()) break;
        }

        cb_train_end(history);
        return history;
    }

    // --- supervised loop with a per-sample elementwise mask (input != target, masked loss) ---
    //
    // Identical to fit_loop_supervised() except each batch also stacks a mask (same
    // stack_time_major() used for input/target, so it reshapes identically) and calls
    // loss_.set_mask() before every forward/backward. See fit_supervised_masked().
    auto fit_loop_supervised_masked(const std::vector<Sample>& train_inputs,
        const std::vector<Sample>& train_targets,
        const std::vector<Sample>& train_masks,
        const std::vector<Sample>& val_inputs,
        const std::vector<Sample>& val_targets,
        const std::vector<Sample>& val_masks) -> std::vector<EpochResult>
    {
        const int N = static_cast<int>(train_inputs.size());
        const int batches_per_epoch = (N + cfg_.batch_size - 1) / cfg_.batch_size;

        std::vector<EpochResult> history;
        history.reserve(static_cast<std::size_t>(cfg_.epochs));

        std::vector<std::size_t> indices(train_inputs.size());
        std::iota(indices.begin(), indices.end(), 0u);
        std::mt19937 rng(cfg_.sampler_shuffle_seed);

        lr_schedule_step_ = 0;

        cb_train_begin(cfg_.epochs);

        for (int epoch = 1; epoch <= cfg_.epochs; ++epoch)
        {
            const auto t_start = std::chrono::steady_clock::now();

            TrainingState state;
            state.epoch = epoch;
            state.total_epochs = cfg_.epochs;
            state.total_batches = batches_per_epoch;
            cb_epoch_begin(state);

            std::shuffle(indices.begin(), indices.end(), rng);

            float train_loss_sum = 0.0F;
            int n_train = 0;
            int batch_idx = 0;

            std::size_t batch_start = 0;
            while (batch_start < train_inputs.size())
            {
                const std::size_t batch_end = std::min(
                    batch_start + static_cast<std::size_t>(cfg_.batch_size), train_inputs.size());

                state.batch = ++batch_idx;
                state.batch_progress = 0.0F;
                state.batch_loss = 0.0F;
                cb_batch_begin(state);

                float batch_loss_sum = 0.0F;
                const std::size_t batch_sample_count = batch_end - batch_start;

                {
                    optimizer_->zero_grad(model_.params());

                    const auto B = static_cast<nn::Index>(batch_sample_count);
                    std::vector<Tensor> inp_parts, tgt_parts, msk_parts;
                    inp_parts.reserve(batch_sample_count);
                    tgt_parts.reserve(batch_sample_count);
                    msk_parts.reserve(batch_sample_count);
                    for (std::size_t k = batch_start; k < batch_end; ++k)
                    {
                        const std::size_t idx = indices[k];
                        inp_parts.push_back(transform(train_inputs[idx], idx));
                        tgt_parts.push_back(train_targets[idx]);
                        msk_parts.push_back(train_masks[idx]);
                    }

                    Tensor batch_inp = stack_time_major(inp_parts);
                    Tensor batch_tgt = stack_time_major(tgt_parts);
                    Tensor batch_msk = stack_time_major(msk_parts);

                    state.batch_progress = 0.3F;
                    cb_batch_progress(state);

                    reset_model_state();
                    Tensor output = model_.forward(batch_inp, true);
                    state.batch_progress = 0.6F;
                    cb_batch_progress(state);

                    loss_.set_target(batch_tgt);
                    // Guarded by if constexpr (not just the static_assert in
                    // fit_supervised_masked) so this function template itself stays
                    // instantiable-but-inert for a LossType without set_mask, matching the
                    // has_reset_state/has_last_mean_rate idiom above instead of leaving a
                    // second, less legible compiler error alongside the static_assert.
                    if constexpr (detail::has_set_mask<LossType, Tensor>::value)
                        loss_.set_mask(batch_msk);
                    Tensor loss_t = loss_.forward(output, true);
                    batch_loss_sum = loss_t.at(0, 0) * static_cast<float>(B);
                    state.batch_loss = loss_t.at(0, 0);
                    state.batch_progress = 0.75F;
                    cb_batch_progress(state);

                    Tensor d_out = loss_.backward(output);
                    model_.backward(d_out);
                    state.batch_progress = 0.9F;
                    cb_batch_progress(state);

                    if (cfg_.grad_clip_norm > 0.0F)
                        clip_grad_norm(model_.params(), cfg_.grad_clip_norm);

                    state.batch_progress = 0.92F;
                    cb_batch_progress(state);

                    apply_lr_schedule();

                    optimizer_->step(model_.params());
                }

                const int bs = static_cast<int>(batch_end - batch_start);
                const float avg_batch_loss = batch_loss_sum / static_cast<float>(bs);
                train_loss_sum += avg_batch_loss * static_cast<float>(bs);
                n_train += bs;

                state.batch_loss = avg_batch_loss;
                state.batch_progress = 1.0F;
                cb_batch_end(state);

                batch_start = batch_end;
            }

            const float avg_train_loss =
                (n_train > 0) ? train_loss_sum / static_cast<float>(n_train) : 0.0F;

            // Validation — chunked exactly like fit_loop_supervised(); see that method's
            // comment for why a single whole-set stack would be wrong for the frame-
            // consuming AEs.
            float avg_val_loss = std::numeric_limits<float>::quiet_NaN();
            if (!val_inputs.empty())
            {
                OptimizerEvalScope _eval_scope(*optimizer_);
                ModelEvalScope _model_eval_scope(model_);

                float val_loss_sum = 0.0F;
                int n_val = 0;
                std::size_t vstart = 0;
                while (vstart < val_inputs.size())
                {
                    const std::size_t vend = std::min(
                        vstart + static_cast<std::size_t>(cfg_.batch_size), val_inputs.size());
                    const std::vector<Tensor> vinp_parts(
                        val_inputs.begin() + static_cast<std::ptrdiff_t>(vstart),
                        val_inputs.begin() + static_cast<std::ptrdiff_t>(vend));
                    const std::vector<Tensor> vtgt_parts(
                        val_targets.begin() + static_cast<std::ptrdiff_t>(vstart),
                        val_targets.begin() + static_cast<std::ptrdiff_t>(vend));
                    const std::vector<Tensor> vmsk_parts(
                        val_masks.begin() + static_cast<std::ptrdiff_t>(vstart),
                        val_masks.begin() + static_cast<std::ptrdiff_t>(vend));

                    Tensor val_inp = stack_time_major(vinp_parts);
                    Tensor val_tgt = stack_time_major(vtgt_parts);
                    Tensor val_msk = stack_time_major(vmsk_parts);

                    reset_model_state();
                    Tensor vout = model_.forward(val_inp, false);
                    loss_.set_target(val_tgt);
                    if constexpr (detail::has_set_mask<LossType, Tensor>::value)
                        loss_.set_mask(val_msk);
                    Tensor vloss_t = loss_.forward(vout, false);

                    const int vbs = static_cast<int>(vend - vstart);
                    val_loss_sum += vloss_t.at(0, 0) * static_cast<float>(vbs);
                    n_val += vbs;
                    vstart = vend;
                }
                avg_val_loss = (n_val > 0) ? val_loss_sum / static_cast<float>(n_val)
                                           : std::numeric_limits<float>::quiet_NaN();
            }

            const auto t_end = std::chrono::steady_clock::now();
            const float ms = std::chrono::duration<float, std::milli>(t_end - t_start).count();

            EpochResult result{epoch, avg_train_loss, avg_val_loss, ms};
            maybe_populate_snn_fields(result);

            state.last_epoch_result = &result;
            cb_epoch_end(state, result);
            history.push_back(result);

            if (cb_should_stop()) break;
        }

        cb_train_end(history);
        return history;
    }
};

} // namespace nn::training

#endif // NN_TRAINING_TRAINER_HPP
