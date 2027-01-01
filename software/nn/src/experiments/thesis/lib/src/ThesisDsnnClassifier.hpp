// The Temporal Deep Residual SNN classifier used by ThesisClassifiers.cpp's
// "dsnn" classifier type. Split into its own header (not a .cpp) because
// every other Module<Backend> type in this codebase is header-only -- see
// include/layers/spiking/LifBPTT.hpp, ThresholdDependentBatchNorm.hpp, etc.
// -- and because ThesisClassifiersInternal.hpp's with_classifier<Fn> template
// constructs it directly, so its definition must be visible wherever that
// template is instantiated regardless.
#pragma once

#include <algorithm>
#include <cstdint>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "Backend.hpp"
#include "FoldResult.hpp"
#include "Meeting01Energy.hpp"
#include "ThesisParameters.hpp"
#include "ThesisSurrogate.hpp"
#include "initializers/kaiming_snn.hpp"
#include "layers/dense/Linear.hpp"
#include "layers/spiking/LifBPTT.hpp"
#include "layers/spiking/ThresholdDependentBatchNorm.hpp"
#include "tensor/Tensor.hpp"
#include "utility/SeedMix.hpp"

namespace thesis
{

// The DSNN's LIF neurons, as the profile declares them (training.snn_time_steps,
// training.membrane_reset, training.surrogate). No member has a default: the only
// constructor asks for the three.
struct DsnnNeuron
{
    DsnnNeuron(int steps, std::string reset, std::string surrogate_name)
        : time_steps(steps), membrane_reset(std::move(reset)), surrogate(std::move(surrogate_name))
    {
    }

    int time_steps;             ///< steps the static feature vector is presented for
    std::string membrane_reset; ///< "zero" (V <- 0) | "subtract" (V <- V - V_th)
    std::string surrogate;      ///< a name make_surrogate() knows (ThesisSurrogate.hpp)
};

inline auto make_dsnn_lif(const DsnnNeuron& n) -> std::shared_ptr<LifBPTTImpl<nn::Backend>>
{
    if (n.time_steps < 1) throw std::invalid_argument("ThesisDsnnClassifier: time_steps < 1");
    if (n.membrane_reset != "zero" && n.membrane_reset != "subtract")
        throw std::invalid_argument(
            "ThesisDsnnClassifier: unknown membrane_reset \"" + n.membrane_reset + "\"");
    return std::make_shared<LifBPTTImpl<nn::Backend>>(n.time_steps,
        /*delta_t=*/thesis::params::kSnnDeltaT,
        /*resistance=*/thesis::params::kSnnResistance,
        /*capacitance=*/thesis::params::kSnnCapacitance,
        /*voltage_threshold=*/thesis::params::kSnnVth,
        /*reset_zero=*/n.membrane_reset == "zero",
        /*reset_potential=*/0.0F,
        /*readout_mode=*/false,
        make_surrogate(n.surrogate));
}

// Initial firing threshold of the LIF layers (make_dsnn_lif gives them the same value). tdBN
// rescales the pre-spike current to N(0,(α·V_th)²), so it must use the same V_th.
constexpr float kSnnVth = thesis::params::kSnnVth;

// Temporal Deep Residual Spiking Neural Network for Thesis.
//
// Unlike a single-step thresholding net, this unrolls genuine LIF dynamics over
// the neuron's time_steps. The static feature vector is rate-encoded by constant-current
// injection: each of the T steps receives the same input row (time-major layout
// (T*B, F) expected by LifBPTT). Spikes integrate over time through LifBPTT
// neurons; the readout is the mean over T of the final linear layer's output (analog
// logits: no LIF follows fc_out, so it emits no spikes). Gradients flow through real BPTT.
//
// Residual structure: each hidden block (Linear→(tdBN)→LIF, all hidden_dim wide)
// is wrapped in an identity skip connection h_out = block(h) + h. Skips are
// parameter-free, so they add no state to serialization. The input stage
// (fc_in: input_dim→hidden_dim) and output stage (fc_out) carry no skip because
// their widths differ from hidden_dim. This matches the deep-residual-SNN design
// of Zheng et al. (AAAI 2021) that tdBN was introduced to train.
//
// Firing-rate regularization (fr_lambda > 0): each spiking layer's mean firing
// rate is pushed into the band [fr_min, fr_max], preventing dead neurons
// (rate→0, gradient vanishes through the surrogate) and bursting neurons
// (rate→1, selectivity lost). The penalty
//   reg = λ · Σ_layers (max(0, fr_min - r)² + max(0, r - fr_max)²)
// is differentiated as d_reg/d_spike = 2λ(r - clamp(r, fr_min, fr_max)) / n and
// injected into the incoming gradient at each LIF spike output during backward,
// mirroring SpikeCountLossImpl. Off when constructed with rate_reg = nullopt.
class ThesisDsnnClassifier : public Module<nn::Backend>
{
   public:
    using Tensor = nn::Tensor;

    /// Firing-rate regularization: weight and target band (see the class comment).
    struct FiringRateBand
    {
        float lambda; ///< > 0
        float min;
        float max;
    };

    /// rate_reg: nullopt = no firing-rate regularization.
    /// tdbn_alpha: nullopt = no tdBN; a value = tdBN with that alpha.
    /// No argument has a default: "off" is spelled nullopt by the caller, so a call can
    /// never inherit a band or an alpha it did not choose.
    ThesisDsnnClassifier(int input_dim,
        int hidden_dim,
        int output_dim,
        int depth,
        std::uint32_t seed,
        std::optional<FiringRateBand> rate_reg,
        std::optional<float> tdbn_alpha,
        const DsnnNeuron& neuron,
        bool residual_shortcut)
        : time_steps_(neuron.time_steps),
          fc_in_(std::make_shared<LinearImpl<nn::Backend>>(input_dim, hidden_dim)),
          lif_in_(make_dsnn_lif(neuron)),
          fc_out_(std::make_shared<LinearImpl<nn::Backend>>(hidden_dim, output_dim)),
          hidden_dim_(hidden_dim),
          out_dim_(output_dim),
          rate_reg_(rate_reg),
          use_tdbn_(tdbn_alpha.has_value()),
          residual_shortcut_(residual_shortcut)
    {
        if (rate_reg_ && rate_reg_->lambda <= 0.0f)
            throw std::invalid_argument(
                "ThesisDsnnClassifier: a firing-rate band needs lambda > 0; pass nullopt to "
                "turn the regularization off");
        const int n_blocks = std::max(0, depth - 1);
        hidden_fc_.reserve(static_cast<size_t>(n_blocks));
        hidden_lif_.reserve(static_cast<size_t>(n_blocks));
        for (int i = 0; i < n_blocks; ++i)
        {
            hidden_fc_.push_back(std::make_shared<LinearImpl<nn::Backend>>(hidden_dim, hidden_dim));
            hidden_lif_.push_back(make_dsnn_lif(neuron));
        }

        spikes_hidden_.resize(static_cast<size_t>(n_blocks));

        // tdBN (Zheng et al., AAAI 2021): one layer after each Linear, before the
        // LIF it feeds, sized to that Linear's output (hidden_dim) and tied to the
        // LIF threshold V_th so the pre-spike current is normalized to N(0,(α·V_th)²).
        if (use_tdbn_)
        {
            tdbn_in_ = std::make_shared<ThresholdDependentBatchNormImpl<nn::Backend>>(
                static_cast<size_t>(hidden_dim), kSnnVth, time_steps_, *tdbn_alpha);
            tdbn_hidden_.reserve(static_cast<size_t>(n_blocks));
            for (int i = 0; i < n_blocks; ++i)
                tdbn_hidden_.push_back(
                    std::make_shared<ThresholdDependentBatchNormImpl<nn::Backend>>(
                        static_cast<size_t>(hidden_dim), kSnnVth, time_steps_, *tdbn_alpha));
        }

        kaimingSNNInitializer(
            fc_in_, nn::seed::tagged_seed(nn::seed::Tag::ClassifierLayer, seed, 0), "e05_dsnn");
        kaimingSNNInitializer(
            fc_out_, nn::seed::tagged_seed(nn::seed::Tag::ClassifierLayer, seed, 1), "e05_dsnn");
        for (size_t i = 0; i < hidden_fc_.size(); ++i)
            kaimingSNNInitializer(hidden_fc_[i],
                nn::seed::tagged_seed(nn::seed::Tag::ClassifierLayer, seed, 2 + i),
                "e05_dsnn");
    }

    // input: (B, D). Returns logits (B, output_dim) = mean over the T steps of fc_out's output.
    auto forward(const Tensor& input, bool requires_grad = true) -> Tensor override
    {
        // cppcheck-suppress duplInheritedMember ; reset_state() overrides Module's virtual
        reset_state();

        const int B = static_cast<int>(input.rows());
        const int D = static_cast<int>(input.cols());
        const int T = time_steps_;

        // Rate-encode: tile the static input across T time steps (time-major).
        Tensor x_t(static_cast<nn::Index>(T * B), static_cast<nn::Index>(D));
        for (int t = 0; t < T; ++t)
            for (int b = 0; b < B; ++b)
                for (int d = 0; d < D; ++d)
                    x_t.at((static_cast<nn::Index>(t) * B) + b, static_cast<nn::Index>(d)) =
                        input.at(static_cast<nn::Index>(b), static_cast<nn::Index>(d));

        // Cache spike trains on every training forward. Needed by the firing-rate
        // regularizer (rate_reg_ set) AND by mean_spike_rate()/sops() so the run
        // diagnostics are populated even when regularization is off. Eval passes
        // (requires_grad == false) don't cache — the last cached train stays the
        // last training batch, matching a spike-loss's last_mean_rate() semantics.
        const bool cache_spikes = requires_grad;

        Tensor h = fc_in_->forward(x_t, requires_grad);
        if (use_tdbn_) h = tdbn_in_->forward(h, requires_grad); // normalize pre-spike current
        h = lif_in_->forward(h, requires_grad);
        if (cache_spikes) spikes_in_ = h; // (T*B, hidden) spike train of input LIF
        // Event counts of THIS pass (training or evaluation), read by inference_ledger().
        events_ = Events{};
        events_.batch = static_cast<double>(B);
        events_.lif_in_spikes = static_cast<double>(h.sum());
        if (!requires_grad) events_.silent_share.push_back(silent_share_of(h));
        for (size_t i = 0; i < hidden_fc_.size(); ++i)
        {
            events_.block_in.push_back(static_cast<double>(h.sum()));
            // Residual block: identity skip around Linear→(tdBN)→LIF. Both the skip
            // and the block output are (T*B, hidden_dim), so the add is elementwise.
            // The spike train regularized/back-propagated is the LIF output `b`
            // (before the skip add); the skip carries only the task gradient.
            const Tensor skip = h;
            Tensor b = hidden_fc_[i]->forward(h, requires_grad);
            if (use_tdbn_) b = tdbn_hidden_[i]->forward(b, requires_grad);
            b = hidden_lif_[i]->forward(b, requires_grad);
            if (cache_spikes) spikes_hidden_[i] = b; // spike train of hidden LIF i
            events_.block_spikes.push_back(static_cast<double>(b.sum()));
            if (!requires_grad) events_.silent_share.push_back(silent_share_of(b));
            h = residual_shortcut_ ? b.add(skip) : b;
        }
        events_.out_in = static_cast<double>(h.sum());
        if (!requires_grad) last_hidden_ = mean_over_steps(h, B);
        Tensor logits_t = fc_out_->forward(h, requires_grad); // (T*B, C)

        const int C = static_cast<int>(logits_t.cols());
        Tensor logits(static_cast<nn::Index>(B), static_cast<nn::Index>(C));
        const float inv_T = 1.0f / static_cast<float>(T);
        for (int b = 0; b < B; ++b)
            for (int c = 0; c < C; ++c)
            {
                float s = 0.0f;
                for (int t = 0; t < T; ++t)
                    s +=
                        logits_t.at((static_cast<nn::Index>(t) * B) + b, static_cast<nn::Index>(c));
                logits.at(static_cast<nn::Index>(b), static_cast<nn::Index>(c)) = s * inv_T;
            }
        return logits;
    }

    // grad_output: (B, C). Returns grad w.r.t. input (B, D).
    auto backward(const Tensor& grad_output) -> Tensor override
    {
        const int B = static_cast<int>(grad_output.rows());
        const int C = static_cast<int>(grad_output.cols());
        const int T = time_steps_;

        // Distribute the mean-over-time readout gradient back to each time step.
        Tensor grad_t(static_cast<nn::Index>(T * B), static_cast<nn::Index>(C));
        const float inv_T = 1.0f / static_cast<float>(T);
        for (int t = 0; t < T; ++t)
            for (int b = 0; b < B; ++b)
                for (int c = 0; c < C; ++c)
                    grad_t.at((static_cast<nn::Index>(t) * B) + b, static_cast<nn::Index>(c)) =
                        grad_output.at(static_cast<nn::Index>(b), static_cast<nn::Index>(c)) *
                        inv_T;

        Tensor g = fc_out_->backward(grad_t);
        for (size_t i = hidden_fc_.size(); i-- > 0;)
        {
            if (residual_shortcut_)
            {
                const Tensor skip_grad = g;                 // deep copy (value-semantics backend)
                add_firing_rate_grad(g, spikes_hidden_[i]); // band penalty on hidden LIF i
                g = hidden_lif_[i]->backward(g);
                if (use_tdbn_) g = tdbn_hidden_[i]->backward(g); // through tdBN (reverse of fwd)
                g = hidden_fc_[i]->backward(g);
                g.add_inplace(skip_grad); // + residual skip path
            }
            else
            {
                add_firing_rate_grad(g, spikes_hidden_[i]); // band penalty on hidden LIF i
                g = hidden_lif_[i]->backward(g);
                if (use_tdbn_) g = tdbn_hidden_[i]->backward(g); // through tdBN (reverse of fwd)
                g = hidden_fc_[i]->backward(g);
            }
        }
        add_firing_rate_grad(g, spikes_in_); // band penalty on input LIF
        g = lif_in_->backward(g);
        if (use_tdbn_) g = tdbn_in_->backward(g);
        g = fc_in_->backward(g); // (T*B, D)

        // Sum the per-step input gradients back onto the single static input.
        const int D = static_cast<int>(g.cols());
        Tensor grad_input(static_cast<nn::Index>(B), static_cast<nn::Index>(D));
        for (int b = 0; b < B; ++b)
            for (int d = 0; d < D; ++d)
            {
                float s = 0.0f;
                for (int t = 0; t < T; ++t)
                    s += g.at((static_cast<nn::Index>(t) * B) + b, static_cast<nn::Index>(d));
                grad_input.at(static_cast<nn::Index>(b), static_cast<nn::Index>(d)) = s;
            }
        return grad_input;
    }

    [[nodiscard]] auto params() -> std::span<Tensor*> override
    {
        param_ptrs_.clear();
        auto add = [this](const std::span<Tensor*>& p)
        { param_ptrs_.insert(param_ptrs_.end(), p.begin(), p.end()); };

        add(fc_in_->params());
        if (use_tdbn_) add(tdbn_in_->params()); // γ, β of the input tdBN
        add(lif_in_->params());

        for (size_t i = 0; i < hidden_fc_.size(); ++i)
        {
            add(hidden_fc_[i]->params());
            if (use_tdbn_) add(tdbn_hidden_[i]->params());
            add(hidden_lif_[i]->params());
        }

        auto out_p = fc_out_->params();
        param_ptrs_.insert(param_ptrs_.end(), out_p.begin(), out_p.end());
        return {param_ptrs_.data(), param_ptrs_.size()};
    }

    auto state_dict() const -> std::map<std::string, Tensor> override
    {
        std::map<std::string, Tensor> out;
        auto merge = [&out](const std::string& prefix, const std::map<std::string, Tensor>& sd)
        {
            for (const auto& kv : sd) out[prefix + kv.first] = kv.second;
        };

        merge("fc_in.", fc_in_->state_dict());
        if (use_tdbn_) merge("tdbn_in.", tdbn_in_->state_dict());
        merge("lif_in.", lif_in_->state_dict());
        for (size_t i = 0; i < hidden_fc_.size(); ++i)
        {
            merge("hidden_fc." + std::to_string(i) + ".", hidden_fc_[i]->state_dict());
            if (use_tdbn_)
                merge("tdbn_hidden." + std::to_string(i) + ".", tdbn_hidden_[i]->state_dict());
            merge("hidden_lif." + std::to_string(i) + ".", hidden_lif_[i]->state_dict());
        }
        merge("fc_out.", fc_out_->state_dict());
        Tensor flag(1, 1);
        flag.at(0, 0) = residual_shortcut_ ? 1.0F : 0.0F;
        out["residual_shortcut"] = flag;
        return out;
    }

    void load_state_dict(const std::map<std::string, Tensor>& sd) override
    {
        const auto it = sd.find("residual_shortcut");
        if (it == sd.end())
            throw std::invalid_argument(
                "ThesisDsnnClassifier: state_dict missing residual_shortcut flag");
        const bool saved = it->second.at(0, 0) >= 0.5F;
        if (saved != residual_shortcut_)
            throw std::invalid_argument("ThesisDsnnClassifier: residual_shortcut mismatch on load");
        auto load_prefix = [&sd](const std::string& prefix, auto& layer)
        {
            std::map<std::string, Tensor> sub;
            for (const auto& kv : sd)
            {
                if (kv.first.rfind(prefix, 0) == 0) sub[kv.first.substr(prefix.size())] = kv.second;
            }
            layer->load_state_dict(sub);
        };

        load_prefix("fc_in.", fc_in_);
        if (use_tdbn_) load_prefix("tdbn_in.", tdbn_in_);
        load_prefix("lif_in.", lif_in_);
        for (size_t i = 0; i < hidden_fc_.size(); ++i)
        {
            load_prefix("hidden_fc." + std::to_string(i) + ".", hidden_fc_[i]);
            if (use_tdbn_) load_prefix("tdbn_hidden." + std::to_string(i) + ".", tdbn_hidden_[i]);
            load_prefix("hidden_lif." + std::to_string(i) + ".", hidden_lif_[i]);
        }
        load_prefix("fc_out.", fc_out_);
    }

    void train(bool on) override
    {
        fc_in_->train(on);
        if (use_tdbn_) tdbn_in_->train(on); // toggle batch vs running stats
        lif_in_->train(on);
        for (size_t i = 0; i < hidden_fc_.size(); ++i)
        {
            hidden_fc_[i]->train(on);
            if (use_tdbn_) tdbn_hidden_[i]->train(on);
            hidden_lif_[i]->train(on);
        }
        fc_out_->train(on);
    }

    void reset_state() override
    {
        lif_in_->reset_state();
        for (auto& l : hidden_lif_) l->reset_state();
    }

    // ── Run diagnostics (the Trainer queries these to fill EpochResult) ──────────
    // Overall mean firing rate across all spiking layers from the last training
    // forward = (total spikes) / (total spike slots). NaN until a training forward
    // has cached spikes. Matches Meeting01's "mean firing rate across all SNN neurons".
    [[nodiscard]] auto mean_spike_rate() const -> float
    {
        double spikes = 0.0;
        double slots = 0.0;
        auto acc = [&](const Tensor& s)
        {
            if (s.size() > 0)
            {
                spikes += static_cast<double>(s.sum());
                slots += static_cast<double>(s.size());
            }
        };
        acc(spikes_in_);
        for (const auto& s : spikes_hidden_) acc(s);
        if (slots == 0.0) return std::numeric_limits<float>::quiet_NaN();
        return static_cast<float>(spikes / slots);
    }

    // Synaptic operations per sample for the last training forward: for each
    // spiking layer, (spikes it emitted over all T steps) × (fan-out = width of the
    // next Linear it drives), summed, then divided by the batch size. 0 when no
    // spikes are cached. This is the spike-driven analog of a dense net's MACs.
    [[nodiscard]] auto sops() const -> long long
    {
        if (spikes_in_.size() == 0) return 0;
        const long long batch = static_cast<long long>(spikes_in_.rows()) / time_steps_;
        if (batch <= 0) return 0;
        // lif_in drives hidden_fc_[0] (fan-out = hidden) or fc_out_ (fan-out = output).
        double total = static_cast<double>(spikes_in_.sum()) *
                       static_cast<double>(hidden_lif_.empty() ? out_dim_ : hidden_dim_);
        for (size_t i = 0; i < spikes_hidden_.size(); ++i)
        {
            const long long fanout = (i + 1 < spikes_hidden_.size()) ? hidden_dim_ : out_dim_;
            total += static_cast<double>(spikes_hidden_[i].sum()) * static_cast<double>(fanout);
        }
        return static_cast<long long>(total / static_cast<double>(batch));
    }

    /// The inference energy of ONE sample, from the event counts of the last forward (call it
    /// right after the evaluation forward): Meeting01Energy's ledger (Lemaire et al. 2022 at
    /// Horowitz 2014 prices), the same model the meeting01 paper uses.
    ///
    /// What is counted, layer by layer (R = T rows per sample):
    ///   fc_in   analog input. `repeated_once` true: the input is the same at every step, so
    ///           the current is computed once, written, and read back by the LIF at each step
    ///           (the primary count, as in meeting01); false: computed at every step (the code
    ///           as it runs, a check).
    ///   LIFs    leak + threshold per (neuron, step), reset + one event write per spike.
    ///   block i / fc_out  a spiking Linear fed by the residual sum h. h holds the spike
    ///           trains of every earlier LIF (the skips add them), and W(a + b) = Wa + Wb, so
    ///           the layer is priced on sum(h) events: an event-driven core routes each earlier
    ///           spike to it again, which the count includes, and no add is needed for the skip.
    ///   readout the mean over the T steps (T adds and one scaling per output).
    ///   include_output false: the vector compared is the last hidden layer (last_hidden()), so
    ///           fc_out and its readout do not exist. That vector is a mean over the T steps too,
    ///           and spikes do not count themselves: each event is read, added to its neuron's
    ///           counter (read and written), and each counter is scaled once at the end.
    ///   tdBN    (when on) inference is an affine map per (neuron, step) with the running
    ///           statistics folded into gamma/beta: the Linear writes its current, tdBN reads it
    ///           and the two parameters, one MAC, and the LIF then integrates a dense current.
    [[nodiscard]] auto inference_ledger(bool repeated_once, bool include_output = true) const
        -> meeting01::EnergyLedger
    {
        if (events_.batch <= 0.0)
            throw std::logic_error("ThesisDsnnClassifier: inference_ledger() before any forward");
        using meeting01::add_dense_fc;
        using meeting01::add_lif;
        using meeting01::add_spiking_fc;
        const double B = events_.batch;
        const double T = time_steps_;
        const double D = static_cast<double>(fc_in_->in_features);
        const double H = hidden_dim_, C = out_dim_;
        const double rows = T * B;
        meeting01::EnergyLedger e;
        auto tdbn = [&]()
        {
            e.fp_macs += rows * H;
            e.access(e.rd_in, rows * H, H);
            e.access(e.rd_param, 2.0 * rows * H, 2.0 * H);
        };
        if (repeated_once)
        {
            add_dense_fc(e, B, D, H, /*writes_output=*/true);
            e.access(e.rd_in, rows * H, H);
        }
        else
            add_dense_fc(e, rows, D, H, /*writes_output=*/use_tdbn_);
        if (use_tdbn_) tdbn();
        add_lif(e, rows, H, events_.lif_in_spikes, false, /*dense_input=*/true);
        for (size_t i = 0; i < hidden_fc_.size(); ++i)
        {
            add_spiking_fc(e, events_.block_in[i], rows, H, H, /*writes_output=*/use_tdbn_);
            if (use_tdbn_) tdbn();
            add_lif(e, rows, H, events_.block_spikes[i], false, /*dense_input=*/use_tdbn_);
        }
        if (include_output)
        {
            add_spiking_fc(e, events_.out_in, rows, H, C, /*writes_output=*/true);
            e.fp_adds += rows * C; // the mean over T
            e.fp_macs += B * C;
            e.access(e.rd_in, rows * C, C);
            e.access(e.wr_out, B * C, C);
        }
        else
        {
            e.fp_adds += events_.out_in;
            e.access(e.rd_in, events_.out_in, H);
            e.access(e.rd_pot, events_.out_in + B * H, H);
            e.access(e.wr_pot, events_.out_in, H);
            e.fp_macs += B * H;
            e.access(e.wr_out, B * H, H);
        }
        return e.scaled(1.0 / B);
    }

    /// The last hidden layer of the last evaluation forward, (B, hidden): what fc_out reads,
    /// averaged over the T steps like the logits are.
    [[nodiscard]] auto last_hidden() const -> const Tensor&
    {
        if (!last_hidden_)
            throw std::logic_error(
                "ThesisDsnnClassifier: last_hidden() needs an evaluation forward");
        return *last_hidden_;
    }

    /// Per LIF layer (input LIF first) in the last forward, which must be an evaluation pass:
    /// the share of (neuron, step, sample) slots holding a spike, and the share of neurons that
    /// never spiked in the whole pass.
    [[nodiscard]] auto layer_spike_stats() const -> std::vector<LayerSpikeStats>
    {
        const std::size_t n_layers = 1 + events_.block_spikes.size();
        if (events_.batch <= 0.0 || events_.silent_share.size() != n_layers)
            throw std::logic_error(
                "ThesisDsnnClassifier: layer_spike_stats() needs an evaluation forward "
                "(requires_grad = false) first");
        const double slots =
            static_cast<double>(time_steps_) * events_.batch * static_cast<double>(hidden_dim_);
        std::vector<LayerSpikeStats> out;
        out.push_back({events_.lif_in_spikes / slots, events_.silent_share[0]});
        for (std::size_t i = 0; i < events_.block_spikes.size(); ++i)
            out.push_back({events_.block_spikes[i] / slots, events_.silent_share[i + 1]});
        return out;
    }

    /// Spikes per sample in the last forward, all LIF layers.
    [[nodiscard]] auto spikes_per_sample() const -> double
    {
        if (events_.batch <= 0.0)
            throw std::logic_error("ThesisDsnnClassifier: spikes_per_sample() before any forward");
        double s = events_.lif_in_spikes;
        for (double b : events_.block_spikes) s += b;
        return s / events_.batch;
    }

   private:
    struct Events
    {
        double batch = 0.0;
        double lif_in_spikes = 0.0;
        std::vector<double> block_in;     // sum(h) entering hidden block i
        std::vector<double> block_spikes; // spikes of hidden LIF i
        double out_in = 0.0;              // sum(h) entering fc_out
        std::vector<double> silent_share; // evaluation passes only: per LIF layer, in order
    };
    Events events_;

    // (T*B, H) time-major -> (B, H), the mean over the T steps.
    [[nodiscard]] auto mean_over_steps(const Tensor& h, int batch) const -> Tensor
    {
        Tensor out(static_cast<nn::Index>(batch), h.cols());
        for (int b = 0; b < batch; ++b)
            for (nn::Index c = 0; c < h.cols(); ++c)
            {
                float sum = 0.0F;
                for (int t = 0; t < time_steps_; ++t)
                    sum += h.at((static_cast<nn::Index>(t) * batch) + b, c);
                out.at(static_cast<nn::Index>(b), c) = sum / static_cast<float>(time_steps_);
            }
        return out;
    }

    // Share of the columns (neurons) of a (T*B, H) spike train with no spike in any row.
    [[nodiscard]] static auto silent_share_of(const Tensor& spikes) -> double
    {
        const auto rows = spikes.rows();
        const auto cols = spikes.cols();
        std::size_t silent = 0;
        for (nn::Index c = 0; c < cols; ++c)
        {
            bool fired = false;
            for (nn::Index r = 0; r < rows && !fired; ++r) fired = spikes.at(r, c) != 0.0f;
            if (!fired) ++silent;
        }
        return static_cast<double>(silent) / static_cast<double>(cols);
    }

    // Add the firing-rate band-penalty gradient of one spiking layer to the
    // incoming gradient g (same shape as the cached spike train). No-op when
    // regularization is disabled or the spike cache is empty (eval pass).
    // d_reg/d_spike = 2λ(r - clamp(r, min, max)) / n, broadcast to all
    // elements (mirrors SpikeCountLossImpl). r = mean firing rate of the layer.
    void add_firing_rate_grad(Tensor& g, const Tensor& spikes) const
    {
        if (!rate_reg_ || spikes.size() == 0) return;
        const float n = static_cast<float>(spikes.size());
        const float r = spikes.sum() / n;
        const float clamped = std::clamp(r, rate_reg_->min, rate_reg_->max);
        const float d_reg = 2.0f * rate_reg_->lambda * (r - clamped) / n;
        if (d_reg != 0.0f) g.add_scalar_inplace(d_reg);
    }

    int time_steps_; // T of every LIF layer; declared first, the initializers read it
    std::optional<Tensor> last_hidden_; // evaluation passes only
    std::shared_ptr<LinearImpl<nn::Backend>> fc_in_;
    std::shared_ptr<LifBPTTImpl<nn::Backend>> lif_in_;
    std::vector<std::shared_ptr<LinearImpl<nn::Backend>>> hidden_fc_;
    std::vector<std::shared_ptr<LifBPTTImpl<nn::Backend>>> hidden_lif_;
    std::shared_ptr<LinearImpl<nn::Backend>> fc_out_;
    std::vector<Tensor*> param_ptrs_;

    int hidden_dim_ = 0; // widths, used to weight SOPs by each layer's fan-out
    int out_dim_ = 0;

    // Firing-rate regularization (band [min, max], weight lambda); nullopt = off.
    std::optional<FiringRateBand> rate_reg_;
    Tensor spikes_in_;                  // cached input-LIF spike train (training only)
    std::vector<Tensor> spikes_hidden_; // cached hidden-LIF spike trains

    // tdBN layers (only constructed when use_tdbn_): one before each LIF.
    bool use_tdbn_ = false;
    bool residual_shortcut_ = true;
    std::shared_ptr<ThresholdDependentBatchNormImpl<nn::Backend>> tdbn_in_;
    std::vector<std::shared_ptr<ThresholdDependentBatchNormImpl<nn::Backend>>> tdbn_hidden_;
};

} // namespace thesis
