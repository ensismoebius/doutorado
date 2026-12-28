/**
 * @file src/experiments/thesis/lib/include/DegradedVoiceCache.hpp
 * @brief Degraded-voice waveforms on disk, shared by every dysphonia unit (Part 14f).
 *
 * The degraded audio of sample `i` depends ONLY on:
 *   (base view fingerprint, voice_sample_rate, voice_native_rate,
 *    degradation profile/level/f0 params/seed, revision, format).
 * It does NOT depend on repetition, outer fold, scope (probes vs test), fusion/modality,
 * extractor, or network.
 *
 * Separate warm job (thesis_warm_degraded_cache.sbatch, phase "warmdegraded") fills the
 * cache in Write mode (atomic temp + rename, trailing FNV-1a 64 checksum). Scoring jobs run
 * in Read mode: any missing, corrupt, or key-mismatched file throws loudly (no silent
 * recomputation).
 */
#pragma once

#include <cstdint>
#include <optional>
#include <string>

#include "ThesisConfig.hpp"
#include "ThesisDataset.hpp"

namespace thesis
{

class DegradedVoiceCache
{
   public:
    enum class Mode
    {
        Write, ///< miss computes via degrade_voices() and writes atomically
        Read   ///< miss, key mismatch, or corrupt file throws loudly
    };

    /// `dir` is created in Write mode if missing; `revision` must be non-empty.
    DegradedVoiceCache(std::string dir, std::string revision, Mode mode);

    /// THESIS_DEGRADED_CACHE (directory), THESIS_DEGRADED_CACHE_REVISION (deploy label),
    /// THESIS_DEGRADED_CACHE_MODE ("read" | "write"). nullopt when unset or empty.
    static auto from_env() -> std::optional<DegradedVoiceCache>;

    /// Canonical cache key covering view fingerprint, rates, degradation params (excluding
    /// scope), revision, and format version.
    [[nodiscard]] auto full_key(const ThesisDatasetView& clean_view,
        const ThesisConfig::Degradation& dg) const -> std::string;

    /// Path of the cache file for `(clean_view, dg)`.
    [[nodiscard]] auto path_for(const ThesisDatasetView& clean_view,
        const ThesisConfig::Degradation& dg) const -> std::string;

    /// Replace every sample's `.audio` in `out_view` with the cached degraded waveforms of
    /// `(clean_view, dg)`. In Write mode, computes via degrade_voices() if missing.
    void apply(const ThesisDatasetView& clean_view,
        ThesisDatasetView& out_view,
        const ThesisConfig::Degradation& dg) const;

    [[nodiscard]] auto mode() const -> Mode
    {
        return mode_;
    }

   private:
    std::string dir_;
    std::string revision_;
    Mode mode_;
};

} // namespace thesis
