#include <algorithm>
#include <cmath>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#include "ThesisFeatureExtraction.hpp"
#include "ThesisParameters.hpp"
#include "wavelet/Types.hpp"
#include "wavelet/WaveletTransformResults.hpp"
#include "wavelet/waveletOperations.hpp"

namespace thesis
{

// ─── scalar descriptors ────────────────────────────────────────────────────
//
// Each descriptor is defined only on enough of a band: ZCR on 2+ samples, Teager on 3+,
// spectral entropy on a band that is not all zeros, jitter/shimmer on 3+ positive peaks
// with a nonzero mean period/amplitude. Outside that they used to return 0 — and jitter
// and shimmer NaN, then turned into 0 by the caller — a value no different from a real
// measurement of 0. They throw now; the caller names the sample and band.

[[noreturn]] void undefined_descriptor(const char* name, const std::string& why)
{
    throw std::domain_error(
        std::string("ThesisHandcraftedFeatures: ") + name + " is undefined for this band: " + why);
}

auto compute_zcr(const std::vector<double>& signal) -> double
{
    if (signal.size() < 2)
        undefined_descriptor("zcr", std::to_string(signal.size()) + " sample(s), needs 2");
    int crossings = 0;
    for (size_t i = 1; i < signal.size(); ++i)
    {
        if ((signal[i] >= 0.0) != (signal[i - 1] >= 0.0)) ++crossings;
    }
    return static_cast<double>(crossings) / static_cast<double>(signal.size() - 1);
}

auto compute_entropy(const std::vector<double>& signal) -> double
{
    if (signal.empty()) undefined_descriptor("entropy", "empty band");
    double total = 0.0;
    for (double v : signal) total += std::abs(v);
    if (total == 0.0) undefined_descriptor("entropy", "every sample is 0");

    double ent = 0.0;
    for (double v : signal)
    {
        double p = std::abs(v) / total;
        if (p > 0.0) ent -= p * std::log2(p);
    }
    return ent;
}

auto compute_teager(const std::vector<double>& signal) -> double
{
    if (signal.size() < 3)
        undefined_descriptor("teager", std::to_string(signal.size()) + " sample(s), needs 3");
    double sum = 0.0;
    for (size_t i = 1; i + 1 < signal.size(); ++i)
        sum += signal[i] * signal[i] - signal[i - 1] * signal[i + 1];
    return sum / static_cast<double>(signal.size() - 2);
}

auto compute_energy(const std::vector<double>& subband) -> double
{
    double e = 0.0;
    for (double v : subband) e += v * v;
    return e;
}

auto compute_jitter(const std::vector<double>& signal, double sample_rate) -> double
{
    std::vector<size_t> peaks;
    for (size_t i = 1; i + 1 < signal.size(); ++i)
    {
        if (signal[i] > signal[i - 1] && signal[i] >= signal[i + 1] && signal[i] > 0.0)
            peaks.push_back(i);
    }
    if (peaks.size() < 3)
        undefined_descriptor("jitter", std::to_string(peaks.size()) + " positive peak(s), needs 3");

    double period_sum = 0.0;
    double diff_sum = 0.0;
    for (size_t k = 1; k < peaks.size(); ++k)
    {
        double T = static_cast<double>(peaks[k] - peaks[k - 1]) / sample_rate;
        period_sum += T;
        if (k > 1)
        {
            double prev_T = static_cast<double>(peaks[k - 1] - peaks[k - 2]) / sample_rate;
            diff_sum += std::abs(T - prev_T);
        }
    }
    double mean_T = period_sum / static_cast<double>(peaks.size() - 1);
    if (mean_T == 0.0) undefined_descriptor("jitter", "mean period is 0");
    return diff_sum / (static_cast<double>(peaks.size() - 2) * mean_T);
}

auto compute_shimmer(const std::vector<double>& signal, double /*sample_rate*/) -> double
{
    std::vector<size_t> peaks;
    for (size_t i = 1; i + 1 < signal.size(); ++i)
    {
        if (signal[i] > signal[i - 1] && signal[i] >= signal[i + 1] && signal[i] > 0.0)
            peaks.push_back(i);
    }
    if (peaks.size() < 3)
        undefined_descriptor(
            "shimmer", std::to_string(peaks.size()) + " positive peak(s), needs 3");

    double amp_sum = 0.0;
    double diff_sum = 0.0;
    for (size_t k = 0; k < peaks.size(); ++k)
    {
        amp_sum += signal[peaks[k]];
        if (k > 0) diff_sum += std::abs(signal[peaks[k]] - signal[peaks[k - 1]]);
    }
    double mean_A = amp_sum / static_cast<double>(peaks.size());
    if (mean_A == 0.0) undefined_descriptor("shimmer", "mean peak amplitude is 0");
    return diff_sum / (static_cast<double>(peaks.size() - 1) * mean_A);
}

void apply_preemphasis(std::vector<double>& signal, double alpha)
{
    for (size_t n = signal.size(); n-- > 1;) signal[n] -= alpha * signal[n - 1];
}

// ─── frequency scale helpers ────────────────────────────────────────────────

namespace
{

// Zwicker & Terhardt (1980) Bark approximation.
double hz_to_bark(double f)
{
    return 13.0 * std::atan(0.00076 * f) + 3.5 * std::atan(std::pow(f / 7500.0, 2.0));
}

// Mel scale, Makhoul & Cosell (1976), ICASSP p. 467 eq. 3 (the thesis cites it there).
double hz_to_mel(double f)
{
    return 2595.0 * std::log10(1.0 + f / 700.0);
}

// Runtime name → mother-wavelet decomposition filter. Coefficient arrays have
// static storage (constexpr in Types.hpp), so returning spans over them is safe.
// Only the tags listed here (all with WaveletTraits specializations) are valid;
// ThesisConfig::validate() rejects any other name before extraction runs.
std::span<const double> wavelet_filter(const std::string& name)
{
    using namespace wavelets;
    static const std::unordered_map<std::string, std::span<const double>> table = {
        {"haar", get_wavelet<Haar>()},
        {"daub4", get_wavelet<Daub4>()},
        {"daub6", get_wavelet<Daub6>()},
        {"daub8", get_wavelet<Daub8>()},
        {"daub10", get_wavelet<Daub10>()},
        {"daub12", get_wavelet<Daub12>()},
        {"daub14", get_wavelet<Daub14>()},
        {"daub16", get_wavelet<Daub16>()},
        {"daub18", get_wavelet<Daub18>()},
        {"daub20", get_wavelet<Daub20>()},
        {"daub22", get_wavelet<Daub22>()},
        {"daub24", get_wavelet<Daub24>()},
        {"daub26", get_wavelet<Daub26>()},
        {"daub28", get_wavelet<Daub28>()},
        {"daub30", get_wavelet<Daub30>()},
        {"daub32", get_wavelet<Daub32>()},
        {"daub34", get_wavelet<Daub34>()},
        {"daub36", get_wavelet<Daub36>()},
        {"daub38", get_wavelet<Daub38>()},
        {"daub40", get_wavelet<Daub40>()},
        {"daub42", get_wavelet<Daub42>()},
        {"daub44", get_wavelet<Daub44>()},
        {"daub46", get_wavelet<Daub46>()},
    };
    const auto it = table.find(name);
    if (it == table.end())
        throw std::invalid_argument("ThesisFeatureExtraction: unknown wavelet \"" + name + "\"");
    return it->second;
}

// Added to each group energy before the Category-2 logarithm, so that a group of zero energy
// (digital silence; a band above the content of an upsampled recording) has a logarithm:
// ln(0 + 1e-10) = -23.03, instead of ln(4.94e-324) = -744.44, which would make one silent
// group an extreme outlier after standardisation. 1e-10 is the value every committed
// Category-2 result was computed with.
constexpr double kLogEnergyFloor = thesis::params::kLogEnergyFloor;

// DCT-II of a real vector: C[k] = sum_n x[n] cos(pi/N (n+0.5) k), k=0..N-1.
// Used for the Category-2 cepstral transform (log energies -> cepstral coeffs).
std::vector<double> dct_ii(const std::vector<double>& x)
{
    const size_t N = x.size();
    std::vector<double> c(N, 0.0);
    if (N == 0) return c;
    for (size_t k = 0; k < N; ++k)
    {
        double acc = 0.0;
        for (size_t n = 0; n < N; ++n)
            acc += x[n] * std::cos(M_PI / static_cast<double>(N) * (static_cast<double>(n) + 0.5) *
                                   static_cast<double>(k));
        c[k] = acc;
    }
    return c;
}

// Group DTWPT sub-bands by perceptual frequency scale.
//
// "lfcc" → each sub-band is its own group (uniform linear spacing).
// "bark" → 24 Bark groups.
// "mel"  → 20 MEL groups.
//
// For Bark/MEL: each sub-band's center frequency is mapped to the scale;
// sub-bands sharing the same scale bin have their coefficients concatenated
// into a single group. Empty bins (no sub-bands mapped to them) are dropped.
//
// Returns a vector of groups; each group is the concatenated coefficients
// of one frequency bin — ready for descriptor computation.
std::vector<std::vector<double>> group_by_scale(const wavelets::WaveletTransformResults& result,
    long n_parts,
    const std::string& scale,
    double sample_rate)
{
    if (scale == "lfcc")
    {
        // Linear spacing: one group per DTWPT sub-band.
        std::vector<std::vector<double>> groups;
        groups.reserve(static_cast<size_t>(n_parts));
        for (long p = 0; p < n_parts; ++p)
        {
            groups.push_back(wavelets::WaveletTransformResults::get_wavelet_packet_transforms(
                result.transformedSignal, p, result.levelsOfTransformation));
        }
        return groups;
    }

    const int n_bands = (scale == "bark") ? thesis::params::kBarkBins : thesis::params::kMelBins;
    const double nyquist = sample_rate / 2.0;
    const double max_sv = (scale == "bark") ? hz_to_bark(nyquist) : hz_to_mel(nyquist);

    std::vector<std::vector<double>> groups(static_cast<size_t>(n_bands));

    for (long p = 0; p < n_parts; ++p)
    {
        // Center frequency of sub-band p (uniform partition of Nyquist).
        double center_hz = (static_cast<double>(p) + 0.5) * nyquist / static_cast<double>(n_parts);
        double sv = (scale == "bark") ? hz_to_bark(center_hz) : hz_to_mel(center_hz);
        int band = static_cast<int>(sv / max_sv * n_bands);
        band = std::clamp(band, 0, n_bands - 1);

        auto coefs = wavelets::WaveletTransformResults::get_wavelet_packet_transforms(
            result.transformedSignal, p, result.levelsOfTransformation);
        auto& g = groups[static_cast<size_t>(band)];
        g.insert(g.end(), coefs.begin(), coefs.end());
    }

    // Drop empty bins — may occur when n_parts < n_bands (low DTWPT levels).
    groups.erase(
        std::remove_if(
            groups.begin(), groups.end(), [](const std::vector<double>& g) { return g.empty(); }),
        groups.end());

    return groups;
}

// ─── handcrafted extraction ─────────────────────────────────────────────────

// One DTWPT over the given signal (a power-of-two length) and the descriptors of each group:
// the "dtwpt" vector s of one window, or of one frame.
auto extract_window(const std::vector<double>& signal,
    const ThesisConfig::HandcraftedConfig& cfg,
    double sample_rate) -> std::vector<double>
{
    using wavelets::PACKET_WAVELET;

    const std::span<const double> filter = wavelet_filter(cfg.wavelet);

    auto result =
        wavelets::malat(signal, filter, PACKET_WAVELET, static_cast<unsigned int>(cfg.dtwpt_level));

    long n_parts = result.get_wavelet_packet_amount_of_parts();

    // Group sub-bands according to the perceptual frequency scale.
    auto groups = group_by_scale(result, n_parts, cfg.scale, sample_rate);

    const std::vector<std::string>& descs = cfg.descriptors;
    bool want_energy = std::find(descs.begin(), descs.end(), "energy") != descs.end();
    bool want_zcr = std::find(descs.begin(), descs.end(), "zcr") != descs.end();
    bool want_entropy = std::find(descs.begin(), descs.end(), "entropy") != descs.end();
    bool want_teager = std::find(descs.begin(), descs.end(), "teager") != descs.end();
    bool want_jitter = std::find(descs.begin(), descs.end(), "jitter") != descs.end();
    bool want_shimmer = std::find(descs.begin(), descs.end(), "shimmer") != descs.end();

    std::vector<double> features;

    // Category 2: log + DCT-II over the band energies → cepstral coefficients
    // (LFCC/MFCC/BFCC by scale). Replaces the raw per-band energy descriptor.
    if (cfg.cepstral)
    {
        // ln(E + kLogEnergyFloor) (declared above). A negative or non-finite energy is not a
        // sum of squares of finite numbers: it throws.
        std::vector<double> log_energies;
        log_energies.reserve(groups.size());
        for (size_t g = 0; g < groups.size(); ++g)
        {
            const double energy = compute_energy(groups[g]);
            if (!(energy >= 0.0) || !std::isfinite(energy))
                undefined_descriptor("cepstral",
                    "group " + std::to_string(g) + " of " + std::to_string(groups.size()) +
                        " has energy " + std::to_string(energy) +
                        ", which is not a sum of squares (check the signal for NaN/Inf)");
            log_energies.push_back(std::log(energy + kLogEnergyFloor));
        }
        const auto cepstral = dct_ii(log_energies);
        features.insert(features.end(), cepstral.begin(), cepstral.end());
    }

    for (const auto& group : groups)
    {
        if (want_energy && !cfg.cepstral) features.push_back(compute_energy(group));
        if (want_zcr) features.push_back(compute_zcr(group));
        if (want_entropy) features.push_back(compute_entropy(group));
        if (want_teager) features.push_back(compute_teager(group));
        if (want_jitter) features.push_back(compute_jitter(group, sample_rate));
        if (want_shimmer) features.push_back(compute_shimmer(group, sample_rate));
    }

    return features;
}

// Population standard deviation over t of rows[t][j], for every column j.
auto column_std(const std::vector<std::vector<double>>& rows) -> std::vector<double>
{
    const std::size_t n = rows.size();
    const std::size_t d = rows.front().size();
    std::vector<double> mean(d, 0.0);
    for (const auto& r : rows)
        for (std::size_t j = 0; j < d; ++j) mean[j] += r[j];
    for (auto& m : mean) m /= static_cast<double>(n);
    std::vector<double> var(d, 0.0);
    for (const auto& r : rows)
        for (std::size_t j = 0; j < d; ++j) var[j] += (r[j] - mean[j]) * (r[j] - mean[j]);
    for (auto& v : var) v = std::sqrt(v / static_cast<double>(n));
    return var;
}

// Central difference over t: out[t-1] = (rows[t+1] - rows[t-1]) / 2, t = 1 .. n-2.
auto central_difference(const std::vector<std::vector<double>>& rows)
    -> std::vector<std::vector<double>>
{
    std::vector<std::vector<double>> out;
    out.reserve(rows.size() - 2);
    for (std::size_t t = 1; t + 1 < rows.size(); ++t)
    {
        std::vector<double> d(rows[t].size());
        for (std::size_t j = 0; j < d.size(); ++j) d[j] = (rows[t + 1][j] - rows[t - 1][j]) / 2.0;
        out.push_back(std::move(d));
    }
    return out;
}

} // namespace

auto extract_handcrafted(const std::vector<double>& signal,
    const ThesisConfig::HandcraftedConfig& cfg,
    double sample_rate) -> std::vector<double>
{
    const std::string& transform = cfg.transform;
    if (transform == "dtwpt")
    {
        // Zero-pad to the next power of two for the DTWPT (a no-op on a power-of-two length).
        std::size_t n = 1;
        while (n < signal.size()) n <<= 1U;
        if (n == signal.size()) return extract_window(signal, cfg, sample_rate);
        std::vector<double> padded(signal);
        padded.resize(n, 0.0);
        return extract_window(padded, cfg, sample_rate);
    }
    if (transform != "dtwpt_frames" && transform != "dtwpt_frames_delta")
        throw std::invalid_argument("extract_handcrafted: unknown transform \"" + transform + "\"");

    const auto frame = static_cast<std::size_t>(cfg.frame_samples.get());
    const auto hop = static_cast<std::size_t>(cfg.hop_samples.get());
    const bool deltas = transform == "dtwpt_frames_delta";
    // Delta-delta needs 2 frames past each edge twice, and its std at least 2 values.
    const std::size_t min_frames = deltas ? 6 : 2;
    if (signal.size() < frame)
        throw std::invalid_argument("extract_handcrafted: a signal of " +
                                    std::to_string(signal.size()) +
                                    " samples is shorter than one "
                                    "frame (" +
                                    std::to_string(frame) + ")");
    const std::size_t n_frames = (signal.size() - frame) / hop + 1;
    if (n_frames < min_frames)
        throw std::invalid_argument("extract_handcrafted: " + transform + " needs at least " +
                                    std::to_string(min_frames) + " frames; a signal of " +
                                    std::to_string(signal.size()) + " samples gives " +
                                    std::to_string(n_frames));

    // Jitter and shimmer compare consecutive peaks of a group's coefficients (not glottal
    // cycles) and need 3 positive peaks in every group. A short frame does not guarantee them:
    // at level 4, 1024 samples leave 64 coefficients per sub-band, and some frames have a
    // sub-band with fewer than 3. Both are therefore read once from the whole window, as the
    // "dtwpt" transform reads them; every other descriptor is read per frame.
    const std::vector<std::string> long_term = {"jitter", "shimmer"};
    ThesisConfig::HandcraftedConfig per_frame = cfg;
    ThesisConfig::HandcraftedConfig whole = cfg;
    std::vector<std::string> short_desc;
    std::vector<std::string> long_desc;
    for (const auto& name : *cfg.descriptors)
    {
        const bool is_long = std::find(long_term.begin(), long_term.end(), name) != long_term.end();
        (is_long ? long_desc : short_desc).push_back(name);
    }
    if (short_desc.empty() && !cfg.cepstral)
        throw std::invalid_argument("extract_handcrafted: " + transform +
                                    " has no short-term descriptor to read per frame (only "
                                    "jitter/shimmer, which are read from the whole window)");
    per_frame.descriptors = short_desc;
    whole.transform = "dtwpt";
    whole.descriptors = long_desc;
    whole.cepstral = false;

    // Frames that do not fit whole are left out (the trailing signal.size() - ((n_frames - 1)
    // * hop + frame) samples), as in the usual short-time analysis; nothing is zero-padded.
    std::vector<std::vector<double>> s;
    s.reserve(n_frames);
    for (std::size_t t = 0; t < n_frames; ++t)
    {
        const auto first = signal.begin() + static_cast<std::ptrdiff_t>(t * hop);
        const std::vector<double> x(first, first + static_cast<std::ptrdiff_t>(frame));
        s.push_back(extract_window(x, per_frame, sample_rate));
        if (s.back().size() != s.front().size())
            throw std::logic_error("extract_handcrafted: frame " + std::to_string(t) + " gave " +
                                   std::to_string(s.back().size()) + " values, frame 0 gave " +
                                   std::to_string(s.front().size()));
    }

    const std::size_t d = s.front().size();
    std::vector<double> features(d, 0.0);
    for (const auto& r : s)
        for (std::size_t j = 0; j < d; ++j) features[j] += r[j];
    for (auto& m : features) m /= static_cast<double>(n_frames);
    const auto std_s = column_std(s);
    features.insert(features.end(), std_s.begin(), std_s.end());
    if (deltas)
    {
        const auto delta = central_difference(s);
        const auto delta2 = central_difference(delta);
        const auto std_d = column_std(delta);
        const auto std_dd = column_std(delta2);
        features.insert(features.end(), std_d.begin(), std_d.end());
        features.insert(features.end(), std_dd.begin(), std_dd.end());
    }
    if (!long_desc.empty())
    {
        const auto window = extract_handcrafted(signal, whole, sample_rate);
        features.insert(features.end(), window.begin(), window.end());
    }
    return features;
}

} // namespace thesis
