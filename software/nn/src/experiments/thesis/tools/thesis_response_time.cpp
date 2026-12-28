/**
 * @file src/experiments/thesis/tools/thesis_response_time.cpp
 * @brief How long one authentication takes, stage by stage, on the machine that runs it.
 *
 * WHY. The models have to answer on a Raspberry Pi 3 within 2 seconds, counted from the end of
 * the recording to the decision. A count of operations does not tell that: it ignores memory,
 * the BLAS and the clock. This tool runs the code of the experiments, one attempt at a time:
 *
 *   signal --(extractor candidate)--> feature vector --(network)--> embedding --(cosine)--> score
 *
 * WHAT IT NEEDS. A per-fold profile (its candidates and its grid) and the size of the signals.
 * No base and no trained weights: every layer here is dense, so the time depends on the sizes,
 * not on the values. The signals are noise plus a 120 Hz tone with the length of a recording,
 * and the networks keep their initial weights. The autoencoder's decoder never runs: it exists
 * for the training only. A fused profile is timed as it runs: early = one extractor on the two
 * signals joined, late = the extractor on each signal.
 *
 * Usage:
 *   thesis_response_time --config <per-fold profile.json> --voice <samples>@<Hz>
 *       --eeg <channels>x<samples>@<Hz> --speakers <n> --repeats <n> --out <file.csv>
 * With --dims <n> the extractors are skipped and the networks read a vector of n values (a second
 * network of the same extractors).
 * After each row it prints "<rows done> <rows in all>" to the standard output, so that whoever
 * started it can follow without another connection to the device (which would disturb the times).
 * One row per stage and configuration: stage (extractor | network | cosine), index in the
 * profile's list, description, size of the feature vector, median_ms, max_ms.
 */

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <functional>
#include <iostream>
#include <numbers>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "../lib/src/ThesisAnnClassifier.hpp"
#include "../lib/src/ThesisDsnnClassifier.hpp"
#include "../lib/src/ThesisFeatureExtractionInternal.hpp"
#include "ThesisConfig.hpp"
#include "ThesisDataset.hpp"
#include "ThesisFeatureExtraction.hpp"
#include "ThesisPca.hpp"

namespace
{

using thesis::ThesisConfig;
using Vector = std::vector<double>;

struct Arguments
{
    std::string config;
    std::string out;
    long voice_samples = 0;
    double voice_rate = 0.0;
    long eeg_channels = 0;
    long eeg_samples = 0;
    double eeg_rate = 0.0;
    int speakers = 0;
    int repeats = 0;
    std::size_t dims = 0; ///< 0 = time the extractors and take the longest vector
};

struct Timing
{
    double median_ms = 0.0;
    double max_ms = 0.0;
};

/// The first run is not counted: it pays for the memory pages and the BLAS threads.
auto time_it(int repeats, const std::function<void()>& run) -> Timing
{
    run();
    std::vector<double> ms;
    for (int i = 0; i < repeats; ++i)
    {
        const auto start = std::chrono::steady_clock::now();
        run();
        ms.push_back(
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start)
                .count());
    }
    std::sort(ms.begin(), ms.end());
    return {ms[ms.size() / 2], ms.back()};
}

auto make_signal(long n, double rate, std::mt19937& rng) -> std::vector<float>
{
    std::normal_distribution<float> noise(0.0F, 0.1F);
    std::vector<float> x(static_cast<std::size_t>(n));
    for (std::size_t i = 0; i < x.size(); ++i)
        x[i] = noise(rng) + static_cast<float>(0.5 * std::sin(2.0 * std::numbers::pi * 120.0 *
                                                              static_cast<double>(i) / rate));
    return x;
}

auto make_view(const Arguments& a) -> thesis::ThesisDatasetView
{
    std::mt19937 rng(42);
    const auto voice = make_signal(a.voice_samples, a.voice_rate, rng);
    const auto eeg = make_signal(a.eeg_channels * a.eeg_samples, a.eeg_rate, rng);
    thesis::ThesisSample s;
    s.audio = nn::Tensor(static_cast<nn::Index>(a.voice_samples), 1);
    for (std::size_t i = 0; i < voice.size(); ++i)
        s.audio.at(static_cast<nn::Index>(i), 0) = voice[i];
    s.eeg =
        nn::Tensor(static_cast<nn::Index>(a.eeg_channels), static_cast<nn::Index>(a.eeg_samples));
    for (long c = 0; c < a.eeg_channels; ++c)
        for (long t = 0; t < a.eeg_samples; ++t)
            s.eeg.at(static_cast<nn::Index>(c), static_cast<nn::Index>(t)) =
                eeg[static_cast<std::size_t>(c * a.eeg_samples + t)];
    s.text_phrase = "synthetic";
    thesis::ThesisDatasetView view;
    view.samples.push_back(std::move(s));
    view.n_subjects = view.n_stimuli = 1;
    view.voice_sample_rate = view.voice_native_rate = a.voice_rate;
    view.eeg_sample_rate = a.eeg_rate;
    return view;
}

/// The signals an attempt of the profile reads, as extract_features_impl takes them from a sample.
auto signals_of(const ThesisConfig& cfg, const thesis::ThesisSample& sample) -> std::vector<Vector>
{
    const std::string& modality = cfg.dataset.modality;
    if (modality == "voice") return {thesis::voice_signal(sample)};
    if (modality == "eeg") return {thesis::eeg_signal(sample)};
    if (cfg.dataset.fusion_mode == "early") return {thesis::fused_early_signal(sample)};
    return {thesis::voice_signal(sample), thesis::eeg_signal(sample)};
}

struct Measured
{
    std::string description;
    std::size_t dims = 0;
    Timing time;
};

/// The autoencoder as run_protocol_ae builds it, without the training: spectrum, frames, encoder.
template <typename Model>
auto time_autoencoder(
    const ThesisConfig& cand, const std::vector<Vector>& signals, int repeats, bool spiking)
    -> Measured
{
    const auto& ae = cand.feature_extraction.autoencoder;
    const std::string encoding = spiking ? ae.encoding.get() : "direct";
    const int steps = encoding == "direct" ? 1 : ae.time_steps.get();
    const auto seed = static_cast<std::uint32_t>(cand.experiment.seed);
    const auto cfg = thesis::build_ae_config(
        ae, steps, seed, spiking ? ae.voltage_threshold.get() : 1.0F, ae.ae_loss_type, spiking);
    Model model(cfg);
    Measured m;
    m.description = ae.model.get() + (spiking ? " " + encoding : "");
    for (const std::string& layer : ae.encoder_layer_spec.get()) m.description += " " + layer;
    m.time = time_it(repeats,
        [&]
        {
            // Late fusion has one model per signal; they have the same sizes, so one is run twice.
            m.dims = 0;
            for (const Vector& signal : signals)
                m.dims += thesis::encode_mean_latents(model,
                    thesis::normalize_signals({signal}),
                    encoding,
                    steps,
                    seed,
                    static_cast<std::size_t>(cfg.latent_size),
                    spiking)
                              .front()
                              .size();
        });
    return m;
}

auto time_pca(const ThesisConfig& cand, const std::vector<Vector>& signals, int repeats) -> Measured
{
    const int k = cand.feature_extraction.pca.n_components;
    std::mt19937 rng(7);
    std::uniform_real_distribution<float> value(0.0F, 1.0F);
    std::vector<std::vector<float>> rows(static_cast<std::size_t>(4 * k),
        std::vector<float>(static_cast<std::size_t>(thesis::kAeInputFeatures)));
    for (auto& row : rows)
        for (float& x : row) x = value(rng);
    const auto pca = thesis::fit_pca(rows, k); // before the clock: it belongs to the training
    Measured m;
    m.description = "pca " + std::to_string(k);
    m.time = time_it(repeats,
        [&]
        {
            m.dims = 0;
            for (const Vector& signal : signals)
                m.dims +=
                    thesis::project_pca(pca, thesis::normalize_signals({signal}).front()).size();
        });
    return m;
}

auto time_handcrafted(const ThesisConfig& cand, const thesis::ThesisDatasetView& view, int repeats)
    -> Measured
{
    const auto& hc = cand.feature_extraction.handcrafted;
    Measured m;
    m.description = "handcrafted " + hc.wavelet.get() + " " + hc.scale.get() +
                    (hc.cepstral.get() ? " cepstral" : " energy") + " level " +
                    std::to_string(hc.dtwpt_level.get());
    m.time = time_it(repeats,
        [&]
        { m.dims = thesis::extract_features(view, cand, nullptr).front().vectors.front().size(); });
    return m;
}

auto time_extractor(const ThesisConfig& cand, const thesis::ThesisDatasetView& view, int repeats)
    -> Measured
{
    const std::string& strategy = cand.feature_extraction.strategy;
    if (strategy == "handcrafted") return time_handcrafted(cand, view, repeats);
    const std::vector<Vector> signals = signals_of(cand, view.samples.front());
    if (strategy == "pca") return time_pca(cand, signals, repeats);
    const std::string& model = cand.feature_extraction.autoencoder.model;
    if (model == "snn-ae")
        return time_autoencoder<nn::models::autoencoder::ProtocolSpikingAutoencoder>(
            cand, signals, repeats, true);
    if (model == "ann-ae")
        return time_autoencoder<nn::models::autoencoder::ProtocolAutoencoder>(
            cand, signals, repeats, false);
    throw std::invalid_argument(
        "thesis_response_time: no timing for the extractor \"" + model + "\"");
}

auto make_input(std::size_t dims) -> nn::Tensor
{
    std::mt19937 rng(11);
    std::normal_distribution<float> value(0.0F, 1.0F); // the vectors are standardized
    nn::Tensor x(1, static_cast<nn::Index>(dims));
    for (std::size_t d = 0; d < dims; ++d) x.at(0, static_cast<nn::Index>(d)) = value(rng);
    return x;
}

/// Every size of the profile's grid. The learning rate and the weight decay change no time.
auto time_networks(const ThesisConfig& cfg, std::size_t dims, int speakers, int repeats)
    -> std::vector<Measured>
{
    const auto& t = cfg.training;
    const bool spiking = cfg.classifier.type == "dsnn";
    const nn::Tensor x = make_input(dims);
    std::vector<Measured> out;
    for (const int width : cfg.selection.hidden_widths.get())
        for (const int blocks : cfg.selection.residual_blocks.get())
        {
            Measured m;
            m.dims = dims;
            m.description = cfg.classifier.type.get() + " width " + std::to_string(width) +
                            " blocks " + std::to_string(blocks);
            const auto seed = static_cast<std::uint32_t>(cfg.experiment.seed);
            const auto run = [&](auto&& net)
            {
                volatile float keep = 0.0F; // the answer is used, so the work cannot be dropped
                m.time = time_it(repeats, [&] { keep = net.forward(x, false).at(0, 0); });
                (void) keep;
            };
            if (spiking)
            {
                m.description += " T " + std::to_string(t.snn_time_steps.get());
                run(thesis::ThesisDsnnClassifier(static_cast<int>(dims),
                    width,
                    speakers,
                    blocks + 1,
                    seed,
                    std::nullopt,
                    std::nullopt,
                    thesis::DsnnNeuron{t.snn_time_steps, t.membrane_reset, t.surrogate},
                    /*residual_shortcut=*/true));
            }
            else
                run(thesis::ThesisAnnClassifier(static_cast<int>(dims),
                    width,
                    speakers,
                    blocks + 1,
                    seed,
                    t.activation,
                    /*residual_shortcut=*/true));
            out.push_back(m);
        }
    return out;
}

/// The comparison with the claimed speaker's enrolment, on vectors as long as the longest the run
/// compares.
auto time_cosine(std::size_t dims, int repeats) -> Measured
{
    const nn::Tensor a = make_input(dims);
    const nn::Tensor b = make_input(dims);
    Measured m;
    m.dims = dims;
    m.description = "cosine";
    volatile double keep = 0.0;
    m.time = time_it(repeats,
        [&]
        {
            double ab = 0.0;
            double aa = 0.0;
            double bb = 0.0;
            for (nn::Index i = 0; i < static_cast<nn::Index>(dims); ++i)
            {
                const double x = a.at(0, i);
                const double y = b.at(0, i);
                ab += x * y;
                aa += x * x;
                bb += y * y;
            }
            keep = ab / std::sqrt(aa * bb);
        });
    (void) keep;
    return m;
}

/// "6x4096@1024" with separators "x@" -> {6, 4096, 1024}; any other shape is refused.
auto numbers_of(const std::string& text, const std::string& separators) -> std::vector<double>
{
    std::vector<double> numbers;
    std::size_t start = 0;
    for (std::size_t k = 0; k <= separators.size(); ++k)
    {
        const std::size_t end =
            k < separators.size() ? text.find(separators[k], start) : text.size();
        const std::string part = end == std::string::npos ? "" : text.substr(start, end - start);
        if (part.empty() || part.find_first_not_of("0123456789.") != std::string::npos)
        {
            std::string message = "\"";
            message.append(text).append("\" is not a list of numbers separated by \"");
            message.append(separators).append("\"");
            throw std::invalid_argument(message);
        }
        numbers.push_back(std::stod(part));
        start = end + 1;
    }
    return numbers;
}

auto parse(int argc, char** argv) -> Arguments
{
    Arguments a;
    const char* usage =
        "usage: thesis_response_time --config <per-fold profile.json> --voice <samples>@<Hz> "
        "--eeg <channels>x<samples>@<Hz> --speakers <n> --repeats <n> --out <file.csv> "
        "[--dims <n>]";
    for (int i = 1; i + 1 < argc; i += 2)
    {
        const std::string key = argv[i];
        const std::string value = argv[i + 1];
        if (key == "--config")
            a.config = value;
        else if (key == "--out")
            a.out = value;
        else if (key == "--speakers")
            a.speakers = std::stoi(value);
        else if (key == "--dims")
            a.dims = std::stoul(value);
        else if (key == "--repeats")
            a.repeats = std::stoi(value);
        else if (key == "--voice")
        {
            const auto v = numbers_of(value, "@");
            a.voice_samples = std::lround(v.at(0));
            a.voice_rate = v.at(1);
        }
        else if (key == "--eeg")
        {
            const auto v = numbers_of(value, "x@");
            a.eeg_channels = std::lround(v.at(0));
            a.eeg_samples = std::lround(v.at(1));
            a.eeg_rate = v.at(2);
        }
        else
            throw std::invalid_argument("unknown argument \"" + key + "\"; " + usage);
    }
    if (argc % 2 == 0 || a.config.empty() || a.out.empty() || a.speakers < 1 || a.repeats < 1 ||
        a.voice_samples < 1 || a.eeg_channels < 1 || a.eeg_samples < 1 || !(a.voice_rate > 0.0) ||
        !(a.eeg_rate > 0.0))
        throw std::invalid_argument(usage);
    return a;
}

void run(const Arguments& a)
{
    const auto cfg = ThesisConfig::from_file(a.config);
    cfg.validate();
    if (!cfg.selection.enabled)
        throw std::invalid_argument(a.config + " has no candidates: give a per-fold profile");
    const auto view = make_view(a);

    std::ofstream out(a.out);
    if (!out) throw std::runtime_error("cannot write " + a.out);
    out << "stage,index,description,dims,median_ms,max_ms\n";
    const std::size_t extractors = a.dims == 0 ? cfg.selection.extractor_candidates.size() : 0;
    const bool has_network = cfg.classifier.type != "cosine";
    const std::size_t rows =
        extractors + 1 +
        (has_network ? cfg.selection.hidden_widths->size() * cfg.selection.residual_blocks->size()
                     : 0);
    std::size_t done = 0;
    const auto write = [&](const char* stage, std::size_t index, const Measured& m)
    {
        char line[64];
        std::snprintf(line, sizeof line, "%zu,%.4f,%.4f", m.dims, m.time.median_ms, m.time.max_ms);
        out << stage << ',' << index << ',' << m.description << ',' << line << '\n';
        out.flush();
        std::cout << ++done << ' ' << rows << '\n' << std::flush; // read while it runs
    };
    std::size_t longest = 0;
    for (std::size_t i = 0; i < extractors; ++i)
    {
        const Measured m =
            time_extractor(cfg.candidate_config(i, cfg.dataset.modality), view, a.repeats);
        longest = std::max(longest, m.dims);
        write("extractor", i, m);
    }
    const std::size_t dims = a.dims > 0 ? a.dims : longest;
    if (has_network)
    {
        const auto networks = time_networks(cfg, dims, a.speakers, a.repeats);
        for (std::size_t i = 0; i < networks.size(); ++i) write("network", i, networks[i]);
    }
    write("cosine", 0, time_cosine(std::max<std::size_t>(dims, 256), a.repeats));
    if (!out) throw std::runtime_error("writing " + a.out + " failed (disk full?)");
}

} // namespace

int main(int argc, char** argv)
{
    try
    {
        run(parse(argc, argv));
        return 0;
    }
    catch (const std::exception& e)
    {
        std::cerr << "[thesis_response_time] ERROR: " << e.what() << "\n";
        return 1;
    }
}
