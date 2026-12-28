/**
 * @file src/experiments/thesis/lib/include/FoldCheckpoint.hpp
 * @brief The finished outer folds of a per-fold run on disk, so a stopped run goes on from the
 *        next one (.wiki/Experiments/Thesis-Per-Fold-Protocol.md, "Going on after a stop").
 *
 * The problem. A per-fold unit writes its files at the very end. A BIOMEX-DB unit with 32 time
 * steps takes about 18 h; stopped by the queue's time limit in the fifth fold, it used to lose
 * the four finished ones.
 *
 * Why this is safe. A fold reads nothing that another fold produced: every random stream starts
 * from the configuration's seed and the row or fold number, so a fold gives the same bits
 * whether or not the others ran before it (PerFoldCheckpoint tests in thesis_per_fold_gtest.cpp).
 *
 * The rule. A saved fold is used only by the run it came from:
 *
 *   identity = revision of the deployed code      (THESIS_FOLD_CHECKPOINT_REVISION)
 *            + fingerprint of the loaded samples  (view_fingerprint)
 *            + every declared configuration key   (seed, run tag and degradation included)
 *
 * The file holds the identity itself. One of another run is refused, never read and never
 * silently recomputed: the caller decides what to do with it. The fold's model file is checked
 * by a hash of its bytes.
 *
 *   <dir>/<run_tag>/fold_<i>.json    one per finished fold, written after the fold's model
 */
#pragma once

#include <cstdint>
#include <optional>
#include <string>

#include "FoldResult.hpp"
#include "ThesisConfig.hpp"

namespace thesis
{

/// The selection of a fold, from the JSON text of the checkpoint's "selection" block. Throws
/// nlohmann::json exceptions when a field is missing.
auto fold_selection_from_text(const std::string& text) -> FoldSelection;

class FoldCheckpoint
{
   public:
    /// `revision` must be non-empty. The directory is made by the first save.
    FoldCheckpoint(std::string dir, std::string revision);

    /// THESIS_FOLD_CHECKPOINT (directory) and THESIS_FOLD_CHECKPOINT_REVISION. nullopt when the
    /// directory is unset or empty; a directory without a revision throws.
    static auto from_env() -> std::optional<FoldCheckpoint>;

    /// The saved fold, or nullopt when there is none, or when it came without its model file (a
    /// copy cut short; logged). Throws std::runtime_error when the file is of another run, cannot
    /// be read, or its model file is another one.
    [[nodiscard]] auto load(const ThesisConfig& cfg, std::uint64_t view_fingerprint, int fold) const
        -> std::optional<FoldResult>;

    /// Writes the fold (temp + rename: a stop leaves a whole file or none).
    void save(
        const ThesisConfig& cfg, std::uint64_t view_fingerprint, const FoldResult& fold) const;

    /// Removes the saved folds of a repetition, after every result of the run was written.
    void discard(const ThesisConfig& cfg) const;

    [[nodiscard]] auto path_for(const ThesisConfig& cfg, int fold) const -> std::string;

   private:
    [[nodiscard]] auto identity(const ThesisConfig& cfg, std::uint64_t view_fingerprint) const
        -> std::string;

    std::string dir_;
    std::string revision_;
};

} // namespace thesis
