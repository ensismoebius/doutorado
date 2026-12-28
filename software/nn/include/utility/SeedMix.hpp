#pragma once

#include <cstdint>
#include <initializer_list>

namespace nn::seed
{

/// Constant domain tags so two random uses never share a stream.
enum class Tag : std::uint64_t
{
    Noise = 1,
    Shuffle = 2,
    Groups = 3,
    Layer = 4,
    ClassifierLayer = 5,
    ClassifierShuffle = 6,
    Signal = 7,
};

/// FNV-1a 64-bit hash (raw 64-bit state).
constexpr auto fnv1a_64(std::initializer_list<std::uint64_t> values) -> std::uint64_t
{
    std::uint64_t h = 1469598103934665603ULL;
    for (std::uint64_t x : values)
    {
        h ^= x;
        h *= 1099511628211ULL;
    }
    return h;
}

/// FNV-1a 64-bit hash folded to 32 bits (exact mix used by thesis::EegPairing::stream_seed).
constexpr auto mix_seed(std::initializer_list<std::uint64_t> values) -> std::uint32_t
{
    const std::uint64_t h = fnv1a_64(values);
    return static_cast<std::uint32_t>(h ^ (h >> 32U));
}

/// Domain-tagged seed with splitmix64 finalizer for strong avalanche at BIOMEX-DB scale.
constexpr auto tagged_seed(Tag tag, std::uint32_t seed, std::uint64_t a = 0, std::uint64_t b = 0)
    -> std::uint32_t
{
    std::uint64_t h =
        fnv1a_64({static_cast<std::uint64_t>(tag), static_cast<std::uint64_t>(seed), a, b});
    h = (h ^ (h >> 30U)) * 0xbf58476d1ce4e5b9ULL;
    h = (h ^ (h >> 27U)) * 0x94d049bb133111ebULL;
    h ^= (h >> 31U);
    return static_cast<std::uint32_t>(h);
}

/// Separate the EEG branch's random stream from the voice branch in late fusion while keeping
/// voice-in-late-fusion equal to voice-alone (`part_tag` is "" or "voice").
constexpr auto signal_seed(std::uint32_t seed, bool is_eeg_branch) -> std::uint32_t
{
    return is_eeg_branch ? tagged_seed(Tag::Signal, seed, 1) : seed;
}

} // namespace nn::seed
