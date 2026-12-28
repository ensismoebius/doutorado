/**
 * @file src/experiments/thesis/lib/include/FoldResult.hpp
 * @brief FoldResult struct (extracted from ThesisClassifiers.hpp).
 */

#pragma once

#include <cstddef>
#include <optional>
#include <string>
#include <vector>

#include "core/training/EpochResult.hpp"

namespace thesis
{

// The inference energy of one test sample through the classifier (the extractor, the same for
// every classifier on one feature set, is not included). Measured on the fold's test pass:
// Meeting01Energy's ledger (Lemaire et al. 2022 at Horowitz 2014 prices, memory-aware).
struct InferenceEnergy
{
    double nj = 0.0;             // primary: memory-aware, a repeated input computed once
    double ops_nj = 0.0;         // its arithmetic part
    double mem_nj = 0.0;         // its memory part
    double nj_as_executed = 0.0; // the DSNN's first layer at every step (= nj for the ANN)
    double nj_sram8k = 0.0;      // every access priced at one SRAM size (sensitivity)
    double nj_sram32k = 0.0;
    double nj_sram1m = 0.0;
    double fp_macs = 0.0;
    double fp_adds = 0.0;
    double accesses = 0.0;
    double spikes = 0.0; // spikes per sample (DSNN); 0 for the ANN
};

// One LIF layer of the DSNN on the fold's test pass (evaluation mode): the share of its
// (neuron, step, sample) slots that hold a spike, and the share of its neurons that never spiked
// on any test sample at any step.
struct LayerSpikeStats
{
    double rate = 0.0;
    double silent_share = 0.0;
};

// Score-normalization metrics (S-norm, Z-norm, T-norm) computed against the fold's clean
// training cohort (Matejka et al., Interspeech 2017). Raw EER/AUC stay untouched.
struct SnormMetrics
{
    double eer_snorm = 0.0;
    double auc_snorm = 0.0;
    double eer_znorm = 0.0;
    double eer_tnorm = 0.0;
    double mean_cohort_score = 0.0;
    /// Enrolments and probes whose cohort scores were all equal (score_norm.hpp): above 0 the
    /// network gave one output for every input and the normalized EER says nothing.
    std::size_t constant_cohorts = 0;
};

// Verification with the last hidden layer as the embedding, on the pass that scored the output
// layer. Under Rule Z (2026-12-28), a pair with an all-zero hidden vector (enrolment mean, probe,
// or cohort row) scores cosine 0.0 and stays in the trials; counts record how many occurred.
// `energy` stops at the hidden layer (no output layer MACs/adds/accesses/memory).
struct HiddenLayerScore
{
    std::optional<double> eer;
    std::optional<double> auc;
    std::size_t zero_embeddings = 0;
    std::size_t cohort_zero_embeddings = 0;
    std::optional<SnormMetrics> snorm;
    std::optional<InferenceEnergy> energy;
    std::string model_path; // saved model whose hidden layer was scored
};

// One extractor candidate of the per-fold protocol (Thesis-Per-Fold-Protocol.md §6), ranked by
// D_pen on the fold's training rows only.
struct ExtractorRank
{
    std::string label;
    double d_penalized = 0.0;
};

// One point of the hyperparameter grid, scored on the inner folds of one outer fold.
struct GridPoint
{
    int hidden_width = 0;
    int residual_blocks = 0; // layer_spec residual:<residual_blocks + 1>
    float learning_rate = 0.0f;
    float weight_decay = 0.0f;
    std::size_t param_count = 0;
    std::vector<double> inner_eer; // one per inner fold, in fold order
    double mean_inner_eer = 0.0;
    // S-norm inner EER (clean inner-training cohort), parallel to inner_eer.
    std::vector<double> inner_eer_snorm;
    double mean_inner_eer_snorm = 0.0;
    // selection.score_hidden_layer only: the same inner models verified with their last hidden
    // layer; an unscorable inner fold (HiddenLayerScore) is empty and rules the point out of the
    // hidden-layer choice.
    std::vector<std::optional<double>> inner_eer_hidden;
    std::optional<double> mean_inner_eer_hidden;
};

// What the per-fold protocol chose inside one outer fold, with everything it chose among, so the
// stability of the choices is reported and not hidden.
struct FoldSelection
{
    std::vector<ExtractorRank> extractors; // in profile order
    std::size_t extractor_index = 0;       // the winner (lowest D_pen, first on ties)
    std::vector<GridPoint> grid;           // empty for the cosine control (nothing to tune)
    std::size_t grid_index = 0;            // the winner (lowest mean inner EER); grid only
    std::size_t param_count = 0;           // the refitted winner's; 0 for the cosine control
    // selection.score_hidden_layer only: the point with the lowest mean hidden-layer inner EER.
    std::optional<std::size_t> hidden_grid_index;
    double fold_ms = 0.0; // wall-clock of the whole fold: extraction, ranking, search, refit, test
};

// The network a score-only fold loaded (run_per_fold_score_only): each fold can have another one,
// so the profile does not say it.
struct ScoredNetwork
{
    std::string layer = "output"; // the layer compared: "output" or "hidden" (the last hidden one)
    bool residual_shortcut = true;
    int residual_blocks = 0;
    std::optional<std::string> surrogate;      // DSNN
    std::optional<std::string> membrane_reset; // DSNN
    std::optional<int> snn_time_steps;         // DSNN
    std::optional<std::string> activation;     // ANN
    std::string trained_in;                    // summary of the run that trained and chose it
};

// Per-fold classification result. A new field also goes into FoldCheckpoint.cpp, or a run that goes
// on after a stop would lose it.
struct FoldResult
{
    int fold = 0;
    double accuracy = 0.0;
    double eer = 0.0;
    double loss = 0.0;
    double f1 = 0.0;
    double precision = 0.0;
    double recall = 0.0;
    double specificity = 0.0; // macro TN/(TN+FP)
    double auc = 0.0;
    std::string model_path;
    std::optional<SnormMetrics> snorm;

    // Per-run stats (mirrors what the Meeting01/Meeting01 pipeline records per run).
    double train_ms = 0.0; // wall-clock to produce this fold's model
    double infer_ms = 0.0; // wall-clock to score the held-out test fold
    // Learning curve of the fold's final model: per-epoch train/val loss, epoch
    // time, and (SNN) mean spike rate + synaptic-operation count. Empty when the
    // trainer produced no epochs (e.g. a cache hit).
    std::vector<nn::training::EpochResult> history;
    // The test pass's energy per sample; nullopt for the cosine control (no network).
    std::optional<InferenceEnergy> energy;
    // DSNN: one entry per LIF layer on the test pass, the input LIF first; empty otherwise.
    std::vector<LayerSpikeStats> test_layers;
    // Hidden-layer verification of this fold's test rows. In a per-fold run it is the score of
    // the network refitted at selection->hidden_grid_index, which may not be the model above.
    std::optional<HiddenLayerScore> hidden;
    // The per-fold protocol's choices for this fold; nullopt in a fixed-configuration run.
    std::optional<FoldSelection> selection;
    // Score-only folds; they are never saved as checkpoints, so FoldCheckpoint.cpp does not know
    // it.
    std::optional<ScoredNetwork> network;
};

} // namespace thesis
