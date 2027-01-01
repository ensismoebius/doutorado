/**
 * @file src/experiments/thesis/lib/src/DegradedVoiceCache.cpp
 * @brief DegradedVoiceCache.hpp (mirrors FeatureDiskCache.cpp).
 */
#include "DegradedVoiceCache.hpp"

#include <unistd.h>

#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <utility>

#include "DegradeVoices.hpp"
#include "FeatureDiskCache.hpp"
#include "ThesisParameters.hpp"
#include "progress/ProgressManager.hpp"

namespace thesis
{

namespace
{

// Last byte = format version. (v2: key uses voice_fingerprint, excluding EEG.)
constexpr char kMagic[8] = {'E', '0', '5', 'D', 'V', '\0', '\0', '\2'};
constexpr std::uint32_t kFormatVersion = 2u;

struct Fnv
{
    std::uint64_t h = 1469598103934665603ULL;
    void bytes(const void* data, std::size_t n)
    {
        const auto* p = static_cast<const unsigned char*>(data);
        for (std::size_t i = 0; i < n; ++i)
        {
            h ^= p[i];
            h *= 1099511628211ULL;
        }
    }
    template <typename T>
    void pod(const T& v)
    {
        bytes(&v, sizeof(T));
    }
    void str(const std::string& s)
    {
        pod(static_cast<std::uint64_t>(s.size()));
        bytes(s.data(), s.size());
    }
    void tensor(const nn::Tensor& t)
    {
        pod(static_cast<std::uint64_t>(t.rows()));
        pod(static_cast<std::uint64_t>(t.cols()));
        bytes(t.data_ptr(), static_cast<std::size_t>(t.rows() * t.cols()) * sizeof(float));
    }
};

auto hex(std::uint64_t v) -> std::string
{
    std::ostringstream oss;
    oss << std::hex << std::setw(16) << std::setfill('0') << v;
    return oss.str();
}

template <typename T>
void write_pod(std::ostream& os, const T& v)
{
    os.write(reinterpret_cast<const char*>(&v), sizeof(T));
}

template <typename T>
auto read_pod(std::istream& is, T& v) -> bool
{
    return static_cast<bool>(is.read(reinterpret_cast<char*>(&v), sizeof(T)));
}

void write_string(std::ostream& os, const std::string& s)
{
    write_pod(os, static_cast<std::uint64_t>(s.size()));
    os.write(s.data(), static_cast<std::streamsize>(s.size()));
}

auto read_string(std::istream& is, std::string& s) -> bool
{
    std::uint64_t n = 0;
    constexpr std::uint64_t kMaxString = 64ULL * 1024ULL * 1024ULL;
    if (!read_pod(is, n) || n > kMaxString) return false;
    s.resize(static_cast<std::size_t>(n));
    return n == 0 || static_cast<bool>(is.read(s.data(), static_cast<std::streamsize>(n)));
}

auto host_name() -> std::string
{
    std::array<char, 256> host{};
    if (::gethostname(host.data(), host.size() - 1) != 0)
        throw std::runtime_error("DegradedVoiceCache: gethostname failed");
    return host.data();
}

auto fmt_double(double v) -> std::string
{
    std::ostringstream oss;
    oss << std::setprecision(std::numeric_limits<double>::max_digits10) << v;
    return oss.str();
}

void append_req_float(std::ostringstream& oss, const char* name, const Required<float>& f)
{
    if (f.declared()) oss << name << "=" << fmt_double(static_cast<double>(f.get())) << "\n";
}

void append_req_str(std::ostringstream& oss, const char* name, const Required<std::string>& s)
{
    if (s.declared()) oss << name << "=" << s.get() << "\n";
}

auto view_audio_checksum(const ThesisDatasetView& view) -> std::uint64_t
{
    Fnv f;
    f.pod(static_cast<std::uint64_t>(view.samples.size()));
    for (const auto& s : view.samples) f.tensor(s.audio);
    return f.h;
}

/// Fingerprint of ONLY the voice side of `view` (sample count, voice rates, row order,
/// labels, and audio float32 bytes). Intentionally excludes EEG and eeg_sample_rate so a
/// degraded voice warmed from a `voice` profile is hit by `earlypron`, `earlyimag`,
/// `latepron`, and `lateimag` alike.
auto voice_fingerprint(const ThesisDatasetView& view) -> std::uint64_t
{
    Fnv f;
    f.pod(static_cast<std::uint64_t>(view.samples.size()));
    f.pod(view.voice_sample_rate);
    f.pod(view.voice_native_rate);
    for (const auto& s : view.samples)
    {
        f.pod(s.subject_id);
        f.pod(s.stimulus);
        f.str(s.text_phrase);
        f.tensor(s.audio);
    }
    return f.h;
}

} // namespace

DegradedVoiceCache::DegradedVoiceCache(std::string dir, std::string revision, Mode mode)
    : dir_(std::move(dir)), revision_(std::move(revision)), mode_(mode)
{
    if (dir_.empty()) throw std::invalid_argument("DegradedVoiceCache: empty directory");
    if (revision_.empty())
        throw std::invalid_argument(
            "DegradedVoiceCache: empty revision; set THESIS_DEGRADED_CACHE_REVISION");
    if (mode_ == Mode::Write) std::filesystem::create_directories(dir_);
}

auto DegradedVoiceCache::from_env() -> std::optional<DegradedVoiceCache>
{
    const char* dir = std::getenv("THESIS_DEGRADED_CACHE");
    if (dir == nullptr || dir[0] == '\0') return std::nullopt;
    const char* rev = std::getenv("THESIS_DEGRADED_CACHE_REVISION");
    const char* mode = std::getenv("THESIS_DEGRADED_CACHE_MODE");
    if (rev == nullptr || rev[0] == '\0')
        throw std::invalid_argument(
            "DegradedVoiceCache: THESIS_DEGRADED_CACHE is set without "
            "THESIS_DEGRADED_CACHE_REVISION");
    const std::string m = mode == nullptr ? "" : mode;
    if (m != "read" && m != "write")
        throw std::invalid_argument(
            "DegradedVoiceCache: THESIS_DEGRADED_CACHE_MODE must be read or write, got \"" + m +
            "\"");
    return DegradedVoiceCache(dir, rev, m == "read" ? Mode::Read : Mode::Write);
}

auto DegradedVoiceCache::full_key(
    const ThesisDatasetView& clean_view, const ThesisConfig::Degradation& dg) const -> std::string
{
    std::ostringstream oss;
    oss << "format=" << kFormatVersion << "\n"
        << "revision=" << revision_ << "\n"
        << "compiled_constants:\n"
        << thesis::params::kCompiledConstants << "\n"
        << "voice_view=" << hex(voice_fingerprint(clean_view)) << "\n"
        << "n_samples=" << clean_view.samples.size() << "\n"
        << "voice_sample_rate=" << fmt_double(clean_view.voice_sample_rate) << "\n"
        << "voice_native_rate=" << fmt_double(clean_view.voice_native_rate) << "\n"
        << "profile=" << dg.profile.get() << "\n"
        << "seed=" << dg.seed.get() << "\n";
    // scope is intentionally excluded: probes vs test share the exact same degraded waveforms.
    append_req_float(oss, "level", dg.level);
    append_req_float(oss, "jitter_pct", dg.jitter_pct);
    append_req_float(oss, "shimmer_db", dg.shimmer_db);
    append_req_float(oss, "f0_depth_pct", dg.f0_depth_pct);
    append_req_float(oss, "rate_hz", dg.rate_hz);
    append_req_str(oss, "break_kind", dg.break_kind);
    append_req_float(oss, "breaks_per_second", dg.breaks_per_second);
    append_req_float(oss, "break_ms", dg.break_ms);
    append_req_float(oss, "period_alt_pct", dg.period_alt_pct);
    append_req_float(oss, "amp_alt_db", dg.amp_alt_db);
    return oss.str();
}

auto DegradedVoiceCache::path_for(
    const ThesisDatasetView& clean_view, const ThesisConfig::Degradation& dg) const -> std::string
{
    Fnv f;
    f.str(full_key(clean_view, dg));
    return (std::filesystem::path(dir_) / (hex(f.h) + ".e05dv")).string();
}

void DegradedVoiceCache::apply(const ThesisDatasetView& clean_view,
    ThesisDatasetView& out_view,
    const ThesisConfig::Degradation& dg) const
{
    if (!dg.enabled.declared() || !dg.enabled.get())
        throw std::invalid_argument("DegradedVoiceCache: degradation is not enabled");
    if (out_view.samples.size() != clean_view.samples.size())
        throw std::invalid_argument(
            "DegradedVoiceCache: out_view sample count differs from clean_view");

    const std::string expected_key = full_key(clean_view, dg);
    const std::string path = path_for(clean_view, dg);
    auto& pm = nn::progress::ProgressManager::instance();

    std::ifstream is(path, std::ios::binary);
    if (is)
    {
        const auto fail = [&path](const std::string& why)
        { throw std::runtime_error("DegradedVoiceCache: " + path + ": " + why); };

        char magic[8]{};
        if (!is.read(magic, sizeof(magic)) || std::memcmp(magic, kMagic, sizeof(kMagic)) != 0)
            fail("bad magic or format version");
        std::string stored_key;
        if (!read_string(is, stored_key)) fail("cannot read key");
        if (stored_key != expected_key)
            fail("stored key differs from expected key (refusing stale/wrong cache entry)");
        std::uint64_t n = 0;
        if (!read_pod(is, n) || n != clean_view.samples.size()) fail("sample count mismatch");
        Fnv check;
        check.pod(n);
        for (std::size_t i = 0; i < clean_view.samples.size(); ++i)
        {
            std::uint64_t rows = 0, cols = 0;
            if (!read_pod(is, rows) || !read_pod(is, cols))
                fail("truncated shape at sample " + std::to_string(i));
            nn::Tensor& dst = out_view.samples[i].audio;
            if (rows != static_cast<std::uint64_t>(clean_view.samples[i].audio.rows()) ||
                cols != static_cast<std::uint64_t>(clean_view.samples[i].audio.cols()))
                fail("shape mismatch at sample " + std::to_string(i));
            if (rows != static_cast<std::uint64_t>(dst.rows()) ||
                cols != static_cast<std::uint64_t>(dst.cols()))
                fail("destination shape mismatch at sample " + std::to_string(i));
            const std::size_t n_bytes = static_cast<std::size_t>(rows * cols) * sizeof(float);
            if (!is.read(reinterpret_cast<char*>(dst.mutable_data_ptr()),
                    static_cast<std::streamsize>(n_bytes)))
                fail("truncated audio at sample " + std::to_string(i));
            check.pod(rows);
            check.pod(cols);
            check.bytes(dst.data_ptr(), n_bytes);
        }
        std::uint64_t stored_crc = 0;
        if (!read_pod(is, stored_crc)) fail("missing trailing checksum");
        if (stored_crc != check.h) fail("checksum mismatch (corrupt cache file)");
        pm.log("[Thesis] degraded voice cache hit: " + path);
        return;
    }

    if (mode_ == Mode::Read)
        throw std::runtime_error("DegradedVoiceCache: missing cache file in read mode: " + path +
                                 " (run thesis_warm_degraded_cache.sbatch first)");

    // Write mode: compute from clean_view and write atomically via temp + rename.
    out_view = clean_view;
    degrade_voices(out_view, dg);

    const std::string tmp = path + "." + host_name() + "." + std::to_string(::getpid()) + ".tmp";
    {
        std::ofstream os(tmp, std::ios::binary | std::ios::trunc);
        if (!os) throw std::runtime_error("DegradedVoiceCache: cannot write temp file: " + tmp);
        os.write(kMagic, sizeof(kMagic));
        write_string(os, expected_key);
        const auto n = static_cast<std::uint64_t>(out_view.samples.size());
        write_pod(os, n);
        for (const auto& s : out_view.samples)
        {
            const auto rows = static_cast<std::uint64_t>(s.audio.rows());
            const auto cols = static_cast<std::uint64_t>(s.audio.cols());
            write_pod(os, rows);
            write_pod(os, cols);
            os.write(reinterpret_cast<const char*>(s.audio.data_ptr()),
                static_cast<std::streamsize>(rows * cols * sizeof(float)));
        }
        write_pod(os, view_audio_checksum(out_view));
        os.flush();
        if (!os)
        {
            std::remove(tmp.c_str());
            throw std::runtime_error("DegradedVoiceCache: write failed: " + tmp);
        }
    }
    std::error_code ec;
    std::filesystem::rename(tmp, path, ec);
    if (ec)
    {
        std::remove(tmp.c_str());
        throw std::runtime_error(
            "DegradedVoiceCache: rename failed " + tmp + " -> " + path + ": " + ec.message());
    }
    pm.log("[Thesis] degraded voice cache wrote: " + path);
}

} // namespace thesis
