/**
 * @file src/experiments/thesis/tests/thesis_per_fold_gtest.cpp
 * @brief The per-fold protocol (ThesisPerFold.hpp, .wiki/Experiments/Thesis-Per-Fold-Protocol.md).
 *
 * The property the protocol exists for is not "the code takes a row list" but this: nothing a
 * test speaker carries can change what its fold chooses. TestSpeakersCannotMoveTheChoices
 * replaces the voice of a fold's test speakers and requires the fold's extractor ranking and
 * every inner EER of its grid to stay bit-identical. A path that ranked or fitted on every row
 * would fail it.
 */
#include <gtest/gtest.h>
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <limits>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "../lib/include/IndexIntersection.hpp"
#include "../lib/include/ThesisOutput.hpp"
#include "../lib/include/ThesisPerFold.hpp"
#include "ThesisTestConfig.hpp"
#include "nlohmann/json.hpp"
#include "statistics/GenuineImpostorEERScorer.hpp"
#include "statistics/GroupKFoldPolicy.hpp"

using namespace thesis;

namespace
{

constexpr int kSpeakers = 8;
constexpr int kPerSpeaker = 6;

nn::Tensor voice(int n, double cycles_per_sample, std::uint32_t noise_seed)
{
    nn::Tensor t(static_cast<nn::Index>(n), 1);
    for (int i = 0; i < n; ++i)
        t.at(i, 0) = test::synthetic_value(i, cycles_per_sample, noise_seed);
    return t;
}

// 8 speakers x 6 utterances, phrases "a"/"e"; each speaker has its own pitch, each utterance a
// small offset, so the spectra separate the speakers.
ThesisDatasetView make_view()
{
    ThesisDatasetView v;
    v.voice_sample_rate = 44100.0;
    v.eeg_sample_rate = 1024.0;
    v.n_subjects = kSpeakers;
    v.n_stimuli = 2;
    for (int s = 1; s <= kSpeakers; ++s)
        for (int k = 0; k < kPerSpeaker; ++k)
        {
            ThesisSample x;
            const double hz = 150.0 + 60.0 * s + 4.0 * k;
            x.audio = voice(1024, hz / 44100.0, static_cast<std::uint32_t>(100 * s + k));
            x.subject_id = s;
            x.stimulus = 1 + k % 2;
            x.text_phrase = k % 2 == 0 ? "a" : "e";
            v.samples.push_back(std::move(x));
        }
    return v;
}

ThesisConfig::ExtractorCandidate pca_candidate(int components)
{
    ThesisConfig::ExtractorCandidate c;
    c.feature_extraction.strategy = "pca";
    c.feature_extraction.pca.n_components = components;
    return c;
}

ThesisConfig::ExtractorCandidate handcrafted_candidate()
{
    ThesisConfig tmp = test::phase00("voice");
    test::set_handcrafted(tmp);
    ThesisConfig::ExtractorCandidate c;
    c.feature_extraction = tmp.feature_extraction;
    return c;
}

auto results_dir() -> std::string
{
    return (std::filesystem::temp_directory_path() /
            ("thesis_per_fold_gtest_" + std::to_string(::getpid())))
        .string();
}

// A per-fold profile built in code: 2 outer folds (4 training speakers), 2 inner folds.
ThesisConfig per_fold_cfg(const std::string& type)
{
    ThesisConfig c = test::phase00("voice");
    c.dataset.results_dir = results_dir();
    c.paraconsistent = ThesisConfig::Paraconsistent{};
    c.paraconsistent.enabled = false;
    c.classifier.enabled = true;
    c.classifier.type = type;
    c.classifier.text_mode = "dependent";
    c.training.k_folds = 2;
    c.training.standardize_features = true;
    c.degradation.enabled = false;
    c.selection.enabled = true;
    c.selection.rank_modality = "voice";
    c.selection.extractor_candidates = {
        pca_candidate(2), pca_candidate(4), handcrafted_candidate()};
    if (type != "cosine")
    {
        c.classifier.residual_shortcut = true;
        c.training.epochs = 2;
        c.training.optimizer_type = "adam";
        c.training.gradient_clip_norm = 0.0f;
        c.training.samples_per_batch = 8;
        c.selection.inner_k = 2;
        c.selection.hidden_widths = std::vector<int>{8, 16};
        c.selection.residual_blocks = std::vector<int>{0};
        c.selection.learning_rates = std::vector<float>{1e-3f};
        c.selection.weight_decays = std::vector<float>{0.0f};
        c.selection.score_hidden_layer = false;
        if (type == "ann") c.training.activation = "relu";
        if (type == "dsnn")
        {
            c.training.firing_rate_reg_lambda = 0.0f;
            c.training.batch_normalization = "none";
            test::set_dsnn_neuron(c);
        }
    }
    c.validate();
    return c;
}

std::set<int> speakers_of(const ThesisDatasetView& v, const std::vector<std::size_t>& rows)
{
    std::set<int> s;
    for (auto r : rows) s.insert(v.samples.at(r).subject_id);
    return s;
}

} // namespace

TEST(PerFoldRows, OuterFoldsAreTheFlatCvFolds)
{
    const auto view = make_view();
    const auto cfg = per_fold_cfg("cosine");
    const auto folds = outer_fold_rows(view.samples, cfg);

    // The fixed-configuration flat CV's split, rebuilt here from its own parts.
    std::vector<int> groups;
    groups.reserve(view.samples.size());
    for (const auto& s : view.samples) groups.push_back(s.subject_id);
    const statistics::GroupKFoldPolicy policy(2, true, cfg.experiment.seed);
    const auto splits = policy.make_splits(view.samples.size(), groups);
    auto ts = make_text_split(view.samples, "dependent", cfg.experiment.seed);
    ASSERT_EQ(folds.size(), splits.size());
    for (std::size_t f = 0; f < folds.size(); ++f)
    {
        EXPECT_EQ(folds[f].train, intersect_indices(splits[f].train_indices, ts.train_indices));
        EXPECT_EQ(folds[f].test, intersect_indices(splits[f].test_indices, ts.test_indices));
        const auto train_spk = speakers_of(view, folds[f].speaker_rows);
        for (int s : speakers_of(view, folds[f].test)) EXPECT_EQ(train_spk.count(s), 0u);
        EXPECT_EQ(train_spk.size(), static_cast<std::size_t>(kSpeakers / 2));
    }
}

TEST(PerFoldRows, InnerFoldsStayInsideTheTrainingSpeakers)
{
    const auto view = make_view();
    const auto cfg = per_fold_cfg("ann");
    const auto ts = make_text_split(view.samples, "dependent", cfg.experiment.seed);
    for (const auto& outer : outer_fold_rows(view.samples, cfg))
    {
        const auto inner = inner_fold_rows(view.samples, outer, cfg);
        ASSERT_EQ(inner.size(), 2u);
        std::set<int> validated;
        for (const auto& in : inner)
        {
            for (auto r : in.train)
                EXPECT_TRUE(std::binary_search(outer.train.begin(), outer.train.end(), r));
            for (auto r : in.validation)
            {
                EXPECT_TRUE(
                    std::binary_search(outer.speaker_rows.begin(), outer.speaker_rows.end(), r));
                EXPECT_NE(std::find(ts.test_indices.begin(), ts.test_indices.end(), r),
                    ts.test_indices.end());
            }
            const auto tr = speakers_of(view, in.train);
            for (int s : speakers_of(view, in.validation))
            {
                EXPECT_EQ(tr.count(s), 0u) << "speaker " << s << " trains and validates";
                validated.insert(s);
            }
        }
        EXPECT_EQ(validated, speakers_of(view, outer.speaker_rows))
            << "every speaker validates once";
    }
}

TEST(PerFoldGrid, OrderConfigAndTieBreaks)
{
    ThesisConfig::Selection s;
    s.hidden_widths = std::vector<int>{64, 128, 256};
    s.residual_blocks = std::vector<int>{0, 1, 2};
    s.learning_rates = std::vector<float>{1e-3f, 3e-4f};
    s.weight_decays = std::vector<float>{0.0f, 1e-4f};
    const auto grid = grid_points(s);
    ASSERT_EQ(grid.size(), 36u);
    EXPECT_EQ(grid[0].hidden_width, 64);
    EXPECT_EQ(grid[1].weight_decay, 1e-4f); // weight decay varies fastest
    EXPECT_EQ(grid[2].learning_rate, 3e-4f);
    EXPECT_EQ(grid[4].residual_blocks, 1);
    EXPECT_EQ(grid[12].hidden_width, 128);

    const auto c = grid_config(per_fold_cfg("ann"), grid[35]);
    EXPECT_EQ(c.classifier.layer_spec.get(),
        (std::vector<std::string>{"linear:256:relu", "residual:3", "linear:N_speakers:identity"}));
    EXPECT_EQ(c.training.learning_rate.get(), 3e-4f);
    EXPECT_EQ(c.training.weight_decay.get(), 1e-4f);

    std::vector<GridPoint> g(3);
    g[0].mean_inner_eer = 0.2;
    g[0].param_count = 50;
    g[1].mean_inner_eer = 0.1;
    g[1].param_count = 90;
    g[2].mean_inner_eer = 0.1;
    g[2].param_count = 40;
    EXPECT_EQ(grid_winner(g), 2u); // tie on EER -> fewer parameters
    g[2].param_count = 90;
    EXPECT_EQ(grid_winner(g), 1u); // full tie -> grid order
}

TEST(PerFoldGrid, HiddenLayerWinnerSkipsPointsItCannotScore)
{
    std::vector<GridPoint> g(3);
    for (auto& p : g) p.param_count = 10;
    EXPECT_THROW((void) hidden_grid_winner(g), std::runtime_error); // nothing eligible
    g[1].mean_inner_eer_hidden = 0.3;
    g[2].mean_inner_eer_hidden = 0.2;
    EXPECT_EQ(hidden_grid_winner(g), 2u);
    g[1].mean_inner_eer_hidden = 0.2;
    EXPECT_EQ(hidden_grid_winner(g), 1u); // full tie -> grid order
    g[2].param_count = 5;
    EXPECT_EQ(hidden_grid_winner(g), 2u); // tie on EER -> fewer parameters
}

// Scoring the hidden layer adds results and moves none of the output layer's.
TEST(PerFoldRun, HiddenLayerScoringLeavesTheOutputLayerAlone)
{
    const auto view = make_view();
    const statistics::GenuineImpostorEERScorer scorer(1);
    for (const std::string type : {"ann", "dsnn"})
    {
        ThesisConfig cfg = per_fold_cfg(type);
        CandidateFeatureCache c0;
        const auto off = run_per_fold(view, cfg, scorer, nullptr, c0);
        cfg.selection.score_hidden_layer = true;
        CandidateFeatureCache c1;
        const auto on = run_per_fold(view, cfg, scorer, nullptr, c1);
        ASSERT_EQ(off.outer_folds.size(), on.outer_folds.size());
        for (std::size_t f = 0; f < off.outer_folds.size(); ++f)
        {
            const auto& a = off.outer_folds[f];
            const auto& b = on.outer_folds[f];
            EXPECT_EQ(a.eer, b.eer) << type;
            EXPECT_FALSE(a.hidden.has_value());
            const HiddenLayerScore h = b.hidden.value_or(HiddenLayerScore{});
            EXPECT_TRUE(b.hidden.has_value()) << type;
            EXPECT_EQ(h.eer.has_value(), h.zero_embeddings == 0) << type;
            const FoldSelection sa = a.selection.value_or(FoldSelection{});
            const FoldSelection sb = b.selection.value_or(FoldSelection{});
            EXPECT_EQ(sa.grid_index, sb.grid_index);
            EXPECT_FALSE(sa.hidden_grid_index.has_value());
            ASSERT_TRUE(sb.hidden_grid_index.has_value());
            ASSERT_EQ(sa.grid.size(), sb.grid.size());
            for (std::size_t g = 0; g < sa.grid.size(); ++g)
            {
                EXPECT_EQ(sa.grid[g].inner_eer, sb.grid[g].inner_eer);
                EXPECT_TRUE(sa.grid[g].inner_eer_hidden.empty());
                EXPECT_EQ(sb.grid[g].inner_eer_hidden.size(), 2u);
            }
        }
    }
    std::filesystem::remove_all(results_dir());
}

TEST(PerFoldExtractor, RankingReadsOnlyTheGivenRowsAndTiesGoFirst)
{
    const auto view = make_view();
    FeatureSet a{"a", {}};
    for (const auto& s : view.samples)
        a.vectors.push_back({static_cast<double>(s.subject_id), static_cast<double>(s.stimulus)});
    FeatureSet b = a;
    b.label = "b";
    const std::vector<std::size_t> rows = {0, 1, 2, 6, 7, 8, 12, 13, 14};
    const auto before = rank_extractors(view.samples, rows, {a, b});
    EXPECT_EQ(before[0].d_penalized, before[1].d_penalized);
    EXPECT_EQ(extractor_winner(before), 0u); // tie -> first in profile order
    b.vectors[40] = {1e6, -1e6};             // a row outside `rows`
    const auto after = rank_extractors(view.samples, rows, {a, b});
    EXPECT_EQ(after[1].d_penalized, before[1].d_penalized);
}

TEST(PerFoldRun, CosineChoosesAnExtractorPerFoldAndTunesNothing)
{
    const auto view = make_view();
    const auto cfg = per_fold_cfg("cosine");
    const statistics::GenuineImpostorEERScorer scorer(1);
    CandidateFeatureCache cache;
    const auto r = run_per_fold(view, cfg, scorer, nullptr, cache);
    EXPECT_EQ(r.feature_set_label, "per-fold-voice");
    EXPECT_FALSE(r.param_count.has_value());
    ASSERT_EQ(r.outer_folds.size(), 2u);
    for (const auto& f : r.outer_folds)
    {
        if (!f.selection.has_value())
        {
            GTEST_FAIL() << "an outer fold has no selection record";
        }
        EXPECT_EQ(f.selection->extractors.size(), 3u);
        EXPECT_TRUE(f.selection->grid.empty());
        EXPECT_EQ(f.selection->param_count, 0u);
        EXPECT_TRUE(std::isfinite(f.eer));
    }
    EXPECT_EQ(cache.clean.size(), 1u); // the handcrafted candidate, extracted once
    const auto again = run_per_fold(view, cfg, scorer, nullptr, cache);
    EXPECT_EQ(again.mean_eer, r.mean_eer);
}

TEST(PerFoldRun, TestSpeakersCannotMoveTheChoices)
{
    auto view = make_view();
    const auto cfg = per_fold_cfg("ann");
    const statistics::GenuineImpostorEERScorer scorer(1);
    CandidateFeatureCache cache_a;
    const auto a = run_per_fold(view, cfg, scorer, nullptr, cache_a);

    // Another voice for every row of fold 0's test speakers, every phrase.
    const auto folds = outer_fold_rows(view.samples, cfg);
    const auto test_spk = speakers_of(view, folds[0].test);
    // Distinct per utterance: these speakers train in fold 1, whose PCA needs real variance.
    for (std::size_t i = 0; i < view.samples.size(); ++i)
    {
        auto& s = view.samples[i];
        if (test_spk.count(s.subject_id) != 0)
            s.audio = voice(1024,
                (2000.0 + 37.0 * static_cast<double>(i)) / 44100.0,
                static_cast<std::uint32_t>(9000 + i));
    }
    CandidateFeatureCache cache_b;
    const auto b = run_per_fold(view, cfg, scorer, nullptr, cache_b);

    ASSERT_TRUE(a.outer_folds[0].selection.has_value());
    ASSERT_TRUE(b.outer_folds[0].selection.has_value());
    const FoldSelection sa = a.outer_folds[0].selection.value_or(FoldSelection{});
    const FoldSelection sb = b.outer_folds[0].selection.value_or(FoldSelection{});
    ASSERT_EQ(sa.extractors.size(), sb.extractors.size());
    for (std::size_t i = 0; i < sa.extractors.size(); ++i)
        EXPECT_EQ(sa.extractors[i].d_penalized, sb.extractors[i].d_penalized)
            << "candidate " << i << ": a test speaker moved the extractor ranking (leak)";
    ASSERT_EQ(sa.grid.size(), 2u);
    for (std::size_t g = 0; g < sa.grid.size(); ++g)
        EXPECT_EQ(sa.grid[g].inner_eer, sb.grid[g].inner_eer)
            << "grid point " << g << ": a test speaker moved the hyperparameter search (leak)";
    EXPECT_EQ(sa.extractor_index, sb.extractor_index);
    EXPECT_EQ(sa.grid_index, sb.grid_index);
    EXPECT_GT(sa.param_count, 0u);
    // ...and the test speakers are still scored: their EER is free to move.
    EXPECT_TRUE(std::isfinite(b.outer_folds[0].eer));
    std::filesystem::remove_all(results_dir());
}

TEST(PerFoldRun, DegradedTwinRefitsTheCleanExtractor)
{
    const auto view = make_view();
    ThesisConfig cfg = per_fold_cfg("cosine");
    // PCA only: the winner is a fitted extractor, so the degraded path refits it.
    cfg.selection.extractor_candidates = {pca_candidate(2), pca_candidate(4)};
    const statistics::GenuineImpostorEERScorer scorer(1);

    // A "degradation" that changes nothing must give the clean result exactly.
    CandidateFeatureCache c0;
    const auto clean = run_per_fold(view, cfg, scorer, nullptr, c0);
    const PerFoldDegradation same{&view, false, 1};
    CandidateFeatureCache c1;
    const auto twin = run_per_fold(view, cfg, scorer, &same, c1);
    ASSERT_EQ(clean.outer_folds.size(), twin.outer_folds.size());
    for (std::size_t f = 0; f < clean.outer_folds.size(); ++f)
        EXPECT_EQ(clean.outer_folds[f].eer, twin.outer_folds[f].eer);

    // A real change of every voice: the refit check passes (the model is the clean one) and
    // the choices, made on clean training rows, do not move.
    // One tone for everybody, noise drawn per utterance: no speaker is left in the voice.
    auto degraded = view;
    for (std::size_t i = 0; i < degraded.samples.size(); ++i)
        degraded.samples[i].audio =
            voice(1024, 3100.0 / 44100.0, static_cast<std::uint32_t>(7000 + i));
    const PerFoldDegradation real{&degraded, false, 1};
    CandidateFeatureCache c2;
    const auto hurt = run_per_fold(view, cfg, scorer, &real, c2);
    for (std::size_t f = 0; f < clean.outer_folds.size(); ++f)
    {
        const auto& h = hurt.outer_folds[f].selection;
        const auto& c = clean.outer_folds[f].selection;
        if (!h.has_value() || !c.has_value())
        {
            GTEST_FAIL() << "outer fold " << f << " has no selection record";
        }
        EXPECT_EQ(h->extractor_index, c->extractor_index);
    }
    EXPECT_GT(hurt.mean_eer, clean.mean_eer);
}

TEST(PerFoldRun, RefusesAProfileWithoutSelection)
{
    const auto view = make_view();
    ThesisConfig cfg = per_fold_cfg("cosine");
    cfg.selection.enabled = false;
    const statistics::GenuineImpostorEERScorer scorer(1);
    CandidateFeatureCache cache;
    EXPECT_THROW((void) run_per_fold(view, cfg, scorer, nullptr, cache), std::logic_error);
}

TEST(PerFoldRun, DegradedTwinRefitsTheCleanAutoencoder)
{
    // The spiking autoencoder with Poisson frames is the extractor most sensitive to how its
    // frames are seeded: the degraded path refits it and run_per_fold compares the training
    // rows bit for bit with the clean fit, throwing on any difference.
    const auto view = make_view();
    ThesisConfig cfg = per_fold_cfg("cosine");
    ThesisConfig tmp = test::phase00("voice");
    test::set_autoencoder(tmp,
        "snn-ae",
        {"linear:16:leaky", "linear:8:identity"},
        {"linear:16:leaky", "linear:output:identity"},
        "mse");
    test::set_snn(tmp, "poisson", 8, 0.2f, 0.0f, 0.0f, 0.0f);
    test::set_training(tmp, 2, 1e-3f, 8);
    ThesisConfig::ExtractorCandidate ae;
    ae.feature_extraction = tmp.feature_extraction;
    ae.training = tmp.training;
    cfg.selection.extractor_candidates = {ae};
    cfg.validate();

    auto degraded = view;
    for (std::size_t i = 0; i < degraded.samples.size(); ++i)
        degraded.samples[i].audio =
            voice(1024, 3100.0 / 44100.0, static_cast<std::uint32_t>(7000 + i));
    const statistics::GenuineImpostorEERScorer scorer(1);
    const PerFoldDegradation real{&degraded, false, 1};
    CandidateFeatureCache cache;
    ClassificationResult r;
    ASSERT_NO_THROW(r = run_per_fold(view, cfg, scorer, &real, cache));
    EXPECT_EQ(r.outer_folds.size(), 2u);
}

// ── Outputs (stage d) ──────────────────────────────────────────────────────────
namespace
{
std::vector<std::string> csv_lines(const std::string& path)
{
    std::ifstream f(path);
    if (!f) throw std::runtime_error("not written: " + path);
    std::vector<std::string> lines;
    for (std::string line; std::getline(f, line);) lines.push_back(line);
    return lines;
}
} // namespace

TEST(PerFoldOutput, SummaryAndCsvsCarryEveryChoice)
{
    const auto view = make_view();
    ThesisConfig cfg = per_fold_cfg("ann");
    const std::string dir = results_dir() + "_out";
    cfg.dataset.results_dir = dir;
    cfg.experiment.run_tag = "pf";
    const statistics::GenuineImpostorEERScorer scorer(1);
    CandidateFeatureCache cache;
    const std::vector<ClassificationResult> results = {
        run_per_fold(view, cfg, scorer, nullptr, cache)};
    write_summary_json(dir, "pf", cfg, results, {}, kSpeakers, 2, view.samples.size(), 0u);
    write_selection_csvs(dir, "pf", results);

    nlohmann::json j;
    {
        std::ifstream f(dir + "/e05_pf_summary.json");
        ASSERT_TRUE(f.good());
        f >> j;
    }
    EXPECT_EQ(j["protocol"], "per-fold");
    EXPECT_FALSE(j.contains("strategy")) << "a per-fold run has no extractor of its own";
    const auto& r = j["results"][0];
    EXPECT_FALSE(r.contains("param_count")) << "each fold's winner has its own";
    ASSERT_EQ(r["fold_models"].size(), 2u);
    for (std::size_t f = 0; f < 2; ++f)
    {
        const auto& sel = r["fold_models"][f]["selection"];
        const FoldSelection& want = results[0].outer_folds[f].selection.value_or(FoldSelection{});
        EXPECT_EQ(sel["extractors"].size(), 3u);
        EXPECT_EQ(sel["extractor_index"], want.extractor_index);
        EXPECT_EQ(sel["extractor_label"], want.extractors.at(want.extractor_index).label);
        ASSERT_EQ(sel["grid"].size(), 2u);
        EXPECT_EQ(sel["grid_index"], want.grid_index);
        EXPECT_EQ(sel["grid"][0]["inner_eer"].size(), 2u);
        EXPECT_EQ(sel["param_count"], want.param_count);
        EXPECT_GT(sel["fold_ms"].get<double>(), 0.0);
    }

    // 2 folds x 3 candidates; 2 folds x 2 points x 2 inner folds; one "chosen" per fold.
    const auto ex = csv_lines(dir + "/e05_pf_selection_extractors.csv");
    const auto grid = csv_lines(dir + "/e05_pf_selection_grid.csv");
    EXPECT_EQ(ex.size(), 1u + 6u);
    EXPECT_EQ(grid.size(), 1u + 8u);
    const auto chosen = [](const std::vector<std::string>& lines)
    {
        return std::count_if(
            lines.begin() + 1, lines.end(), [](const std::string& l) { return l.back() == '1'; });
    };
    EXPECT_EQ(chosen(ex), 2);
    EXPECT_EQ(chosen(grid), 4); // the winner's row of each inner fold
    std::filesystem::remove_all(dir);
}

TEST(PerFoldOutput, FixedRunKeepsItsStrategyAndHasNoSelectionFiles)
{
    ThesisConfig cfg = test::phase00("voice");
    test::set_handcrafted(cfg);
    cfg.validate();
    const std::string dir = results_dir() + "_fixed";
    write_summary_json(dir, "fx", cfg, {}, {}, kSpeakers, 2, 48, 0u);
    nlohmann::json j;
    {
        std::ifstream f(dir + "/e05_fx_summary.json");
        ASSERT_TRUE(f.good());
        f >> j;
    }
    EXPECT_EQ(j["protocol"], "fixed");
    EXPECT_EQ(j["strategy"], "handcrafted");

    ClassificationResult r;
    r.outer_folds.resize(2);
    EXPECT_THROW(write_selection_csvs(dir, "fx", {r}), std::logic_error) << "no selection";
    r.outer_folds[1].selection = FoldSelection{};
    EXPECT_THROW(write_selection_csvs(dir, "fx", {r}), std::logic_error) << "a mix";
    std::filesystem::remove_all(dir);
}

// ── On-disk feature cache (FeatureDiskCache.hpp) ───────────────────────────────────
namespace
{
auto cache_dir(const std::string& name) -> std::string
{
    const auto d = std::filesystem::temp_directory_path() /
                   ("thesis_fc_gtest_" + std::to_string(::getpid()) + "_" + name);
    std::filesystem::remove_all(d);
    return d.string();
}

FeatureSet small_set(double base)
{
    return FeatureSet{"hc", {{base, 1.0}, {base + 2.0, 3.0}, {base + 4.0, 5.0}}};
}
} // namespace

TEST(FeatureDiskCache, FingerprintSeesEveryValueAndLabel)
{
    const auto view = make_view();
    const auto h = view_fingerprint(view);
    EXPECT_EQ(view_fingerprint(make_view()), h);
    auto a = view;
    a.samples[17].audio.at(500, 0) += 1e-6f;
    EXPECT_NE(view_fingerprint(a), h) << "one audio value";
    auto b = view;
    b.samples[3].text_phrase = "i";
    EXPECT_NE(view_fingerprint(b), h) << "a phrase";
    auto c = view;
    c.samples[3].subject_id = 99;
    EXPECT_NE(view_fingerprint(c), h) << "a speaker";
    auto d = view;
    d.voice_sample_rate = 16000.0;
    EXPECT_NE(view_fingerprint(d), h) << "the rate";
}

TEST(FeatureDiskCache, WritesOnceThenReadsTheSameBits)
{
    const auto dir = cache_dir("roundtrip");
    const FeatureDiskCache w(dir, "rev1", FeatureDiskCache::Mode::Write);
    int computed = 0;
    const auto compute = [&]()
    {
        ++computed;
        return small_set(0.1);
    };
    const auto first = w.load_or_compute("k", 3, compute);
    const auto second = w.load_or_compute("k", 3, compute);
    EXPECT_EQ(computed, 1);
    EXPECT_EQ(first.vectors, second.vectors);
    EXPECT_EQ(first.label, second.label);

    const FeatureDiskCache r(dir, "rev1", FeatureDiskCache::Mode::Read);
    EXPECT_EQ(r.load_or_compute("k", 3, compute).vectors, first.vectors);
    EXPECT_EQ(computed, 1) << "read mode reads";
    EXPECT_THROW((void) r.load_or_compute("other", 3, compute), std::runtime_error)
        << "a miss in read mode stops the run";
    EXPECT_THROW((void) r.load_or_compute("k", 4, compute), std::runtime_error) << "another height";

    // Another code revision is another key: nothing is reused across deploys.
    const FeatureDiskCache r2(dir, "rev2", FeatureDiskCache::Mode::Read);
    EXPECT_THROW((void) r2.load_or_compute("k", 3, compute), std::runtime_error);
    EXPECT_NE(r2.path_for("k"), r.path_for("k"));
    std::filesystem::remove_all(dir);
}

TEST(FeatureDiskCache, RefusesACorruptOrForeignFile)
{
    const auto dir = cache_dir("corrupt");
    const FeatureDiskCache w(dir, "rev1", FeatureDiskCache::Mode::Write);
    (void) w.load_or_compute("k", 3, []() { return small_set(0.1); });
    const auto path = w.path_for("k");

    // Another key's file under this key's name (a collision): refused, not read.
    std::filesystem::copy_file(path, w.path_for("j"));
    EXPECT_THROW(
        (void) w.load_or_compute("j", 3, []() { return small_set(9.0); }), std::runtime_error);

    // A truncated body.
    const auto size = std::filesystem::file_size(path);
    std::filesystem::resize_file(path, size - 12);
    EXPECT_THROW(
        (void) w.load_or_compute("k", 3, []() { return small_set(0.1); }), std::runtime_error);
    std::filesystem::remove_all(dir);
}

TEST(FeatureDiskCache, EnvironmentIsStrict)
{
    const auto dir = cache_dir("env");
    ::unsetenv("THESIS_FEATURE_CACHE");
    ::unsetenv("THESIS_FEATURE_CACHE_REVISION");
    ::unsetenv("THESIS_FEATURE_CACHE_MODE");
    EXPECT_FALSE(FeatureDiskCache::from_env().has_value());
    ::setenv("THESIS_FEATURE_CACHE", dir.c_str(), 1);
    EXPECT_THROW((void) FeatureDiskCache::from_env(), std::invalid_argument) << "no revision";
    ::setenv("THESIS_FEATURE_CACHE_REVISION", "rev1", 1);
    EXPECT_THROW((void) FeatureDiskCache::from_env(), std::invalid_argument) << "no mode";
    ::setenv("THESIS_FEATURE_CACHE_MODE", "readwrite", 1);
    EXPECT_THROW((void) FeatureDiskCache::from_env(), std::invalid_argument) << "bad mode";
    ::setenv("THESIS_FEATURE_CACHE_MODE", "read", 1);
    const auto c = FeatureDiskCache::from_env();
    if (!c.has_value())
    {
        GTEST_FAIL() << "a complete environment gave no cache";
    }
    EXPECT_EQ(c->mode(), FeatureDiskCache::Mode::Read);
    ::unsetenv("THESIS_FEATURE_CACHE");
    ::unsetenv("THESIS_FEATURE_CACHE_REVISION");
    ::unsetenv("THESIS_FEATURE_CACHE_MODE");
    std::filesystem::remove_all(dir);
}

TEST(FeatureDiskCache, PerFoldRunIsTheSameWithAndWithoutIt)
{
    const auto view = make_view();
    const auto cfg = per_fold_cfg("cosine"); // 2 PCA + 1 handcrafted candidate
    const statistics::GenuineImpostorEERScorer scorer(1);
    CandidateFeatureCache plain;
    const auto without = run_per_fold(view, cfg, scorer, nullptr, plain);

    const auto dir = cache_dir("perfold");
    // The warm step writes the handcrafted candidate, and only that one.
    const FeatureDiskCache w(dir, "rev1", FeatureDiskCache::Mode::Write);
    CandidateFeatureCache warm;
    warm.disk = &w;
    EXPECT_EQ(warm_feature_cache(view, cfg, warm), 1u);

    // A new process (new in-memory cache) in read mode: same choices, same numbers.
    const FeatureDiskCache r(dir, "rev1", FeatureDiskCache::Mode::Read);
    CandidateFeatureCache reader;
    reader.disk = &r;
    const auto with = run_per_fold(view, cfg, scorer, nullptr, reader);
    ASSERT_EQ(with.outer_folds.size(), without.outer_folds.size());
    for (std::size_t f = 0; f < with.outer_folds.size(); ++f)
    {
        EXPECT_EQ(with.outer_folds[f].eer, without.outer_folds[f].eer);
        const auto a = with.outer_folds[f].selection.value_or(FoldSelection{});
        const auto b = without.outer_folds[f].selection.value_or(FoldSelection{});
        ASSERT_EQ(a.extractors.size(), b.extractors.size());
        for (std::size_t i = 0; i < a.extractors.size(); ++i)
            EXPECT_EQ(a.extractors[i].d_penalized, b.extractors[i].d_penalized);
    }

    // Read mode cannot warm, and another view is a miss.
    CandidateFeatureCache refused;
    refused.disk = &r;
    EXPECT_THROW((void) warm_feature_cache(view, cfg, refused), std::invalid_argument);
    auto other = view;
    other.samples[0].audio.at(10, 0) += 0.5f;
    CandidateFeatureCache miss;
    miss.disk = &r;
    EXPECT_THROW((void) run_per_fold(other, cfg, scorer, nullptr, miss), std::runtime_error);
    std::filesystem::remove_all(dir);
}

// ── Going on after a stop (FoldCheckpoint.hpp) ─────────────────────────────────
namespace
{

auto checkpoint_dir() -> std::string
{
    return (std::filesystem::temp_directory_path() /
            ("thesis_fold_checkpoint_gtest_" + std::to_string(::getpid())))
        .string();
}

auto read_json(const std::string& path) -> nlohmann::json
{
    std::ifstream is(path);
    if (!is) throw std::runtime_error("not written: " + path);
    return nlohmann::json::parse(is);
}

// Everything a saved fold holds except wall-clock times, the hash of its model included.
// The mean cohort score is compared to 12 decimals: between two equal runs, stopped or not, it can
// differ in its last bit (6e-17, measured 2026-12-28; in 8 of 14 runs with 4 threads, and with one
// thread when other tests ran before). The cause was not isolated. No EER or AUC ever differed.
auto without_times(nlohmann::json saved) -> nlohmann::json
{
    auto& r = saved.at("result");
    const auto round_mean = [](nlohmann::json& holder)
    {
        if (!holder.contains("snorm") || holder["snorm"].is_null()) return;
        auto& mean = holder["snorm"].at("mean_cohort_score");
        if (mean.is_number()) mean = std::round(mean.get<double>() * 1e12) / 1e12;
    };
    round_mean(r);
    if (!r.at("hidden").is_null()) round_mean(r["hidden"]);
    r.erase("train_ms");
    r.erase("infer_ms");
    for (auto& e : r.at("history")) e.erase("epoch_ms");
    r.at("selection").erase("fold_ms");
    return saved;
}

// A profile whose folds exercise the network `type`, with a spiking autoencoder fitted in each
// fold when asked: its Poisson frames are the random stream most sensitive to how it is seeded.
auto checkpoint_cfg(const std::string& type, bool autoencoder) -> ThesisConfig
{
    ThesisConfig cfg = per_fold_cfg(type);
    if (type != "cosine") cfg.selection.score_hidden_layer = true;
    if (autoencoder)
    {
        ThesisConfig tmp = test::phase00("voice");
        test::set_autoencoder(tmp,
            "snn-ae",
            {"linear:16:leaky", "linear:8:identity"},
            {"linear:16:leaky", "linear:output:identity"},
            "mse");
        test::set_snn(tmp, "poisson", 8, 0.2f, 0.0f, 0.0f, 0.0f);
        test::set_training(tmp, 2, 1e-3f, 8);
        ThesisConfig::ExtractorCandidate ae;
        ae.feature_extraction = tmp.feature_extraction;
        ae.training = tmp.training;
        cfg.selection.extractor_candidates = {ae};
    }
    cfg.validate();
    return cfg;
}

} // namespace

TEST(PerFoldCheckpoint, AStoppedRunEndsWithTheBitsOfAWholeOne)
{
    const auto view = make_view();
    const statistics::GenuineImpostorEERScorer scorer(1);
    for (const auto& [type, autoencoder] : std::vector<std::pair<std::string, bool>>{
             {"ann", false}, {"dsnn", false}, {"dsnn", true}, {"cosine", true}})
    {
        SCOPED_TRACE(type + (autoencoder ? " with an autoencoder" : ""));
        std::filesystem::remove_all(checkpoint_dir());
        std::filesystem::remove_all(results_dir());
        const auto cfg = checkpoint_cfg(type, autoencoder);

        CandidateFeatureCache c0;
        const auto whole = run_per_fold(view, cfg, scorer, nullptr, c0);
        // The same run in a process that saves its folds.
        const FoldCheckpoint checkpoint(checkpoint_dir(), "rev1");
        CandidateFeatureCache c1;
        (void) run_per_fold(view, cfg, scorer, nullptr, c1, 0, &checkpoint);
        const auto first = read_json(checkpoint.path_for(cfg, 0));
        const auto second = read_json(checkpoint.path_for(cfg, 1));

        // Stopped inside the second fold: neither its record nor a whole model is there.
        std::filesystem::remove(checkpoint.path_for(cfg, 1));
        const auto model = second.at("result").at("model_path").get<std::string>();
        if (!model.empty()) std::ofstream(model, std::ios::trunc) << "half a model";
        CandidateFeatureCache c2;
        const auto resumed = run_per_fold(view, cfg, scorer, nullptr, c2, 0, &checkpoint);

        ASSERT_EQ(resumed.outer_folds.size(), whole.outer_folds.size());
        // The first fold was read (its own clock came back), the second one was run.
        const FoldSelection read = resumed.outer_folds[0].selection.value_or(FoldSelection{});
        EXPECT_EQ(read.fold_ms, first.at("result").at("selection").at("fold_ms").get<double>());
        EXPECT_EQ(without_times(read_json(checkpoint.path_for(cfg, 0))), without_times(first));
        EXPECT_EQ(without_times(read_json(checkpoint.path_for(cfg, 1))), without_times(second));

        // And both are the folds of the run that saved nothing.
        const FoldCheckpoint other(checkpoint_dir() + "/whole", "rev1");
        for (const auto& fold : whole.outer_folds)
        {
            other.save(cfg, view_fingerprint(view), fold);
            EXPECT_EQ(without_times(read_json(other.path_for(cfg, fold.fold))),
                without_times(read_json(checkpoint.path_for(cfg, fold.fold))));
        }
        EXPECT_EQ(resumed.mean_eer, whole.mean_eer);
        EXPECT_EQ(resumed.std_eer, whole.std_eer);

        checkpoint.discard(cfg);
        EXPECT_FALSE(checkpoint.load(cfg, view_fingerprint(view), 0).has_value());
    }
    std::filesystem::remove_all(checkpoint_dir());
    std::filesystem::remove_all(results_dir());
}

TEST(PerFoldCheckpoint, EveryNumberComesBackWithItsBits)
{
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const double inf = std::numeric_limits<double>::infinity();
    std::filesystem::remove_all(checkpoint_dir());
    const auto cfg = per_fold_cfg("ann");
    const FoldCheckpoint checkpoint(checkpoint_dir(), "rev1");
    FoldResult f;
    f.fold = 3;
    f.accuracy = nan;
    f.eer = 0.1 + 0.2;
    f.loss = 1.0 / 3.0;
    f.f1 = inf;
    f.precision = -inf;
    f.recall = 5e-324;
    f.specificity = -0.0;
    f.auc = 0.7;
    f.train_ms = 1234.5678;
    f.infer_ms = 0.1;
    f.history = {{1, 0.1f, 1.0f / 3.0f, 12.5f, std::numeric_limits<float>::quiet_NaN(), 0},
        {2, 0.01f, 3e-39f, 7.0f, 0.3f, 9007199254740993LL}};
    f.energy = InferenceEnergy{0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.1, 1.2};
    f.test_layers = {{0.1, 0.2}, {0.3, 1.0}};
    f.hidden = HiddenLayerScore{std::nullopt, 0.3, 4};
    FoldSelection s;
    s.extractors = {{"a", 0.1}, {"b \"quoted\" ção", nan}};
    s.extractor_index = 1;
    GridPoint p;
    p.hidden_width = 8;
    p.residual_blocks = 2;
    p.learning_rate = 1e-3f;
    p.weight_decay = 1e-4f;
    p.param_count = 99;
    p.inner_eer = {0.1, 0.3};
    p.mean_inner_eer = 0.2;
    p.inner_eer_hidden = {std::nullopt, 0.4};
    p.mean_inner_eer_hidden = 0.45;
    s.grid = {p};
    s.grid_index = 0;
    s.param_count = 99;
    s.hidden_grid_index = 0;
    s.fold_ms = 1e7 / 3.0;
    f.selection = s;

    checkpoint.save(cfg, 7, f);
    const FoldResult g = checkpoint.load(cfg, 7, 3).value_or(FoldResult{});
    EXPECT_TRUE(std::isnan(g.accuracy));
    EXPECT_EQ(g.eer, f.eer);
    EXPECT_EQ(g.loss, f.loss);
    EXPECT_EQ(g.f1, inf);
    EXPECT_EQ(g.precision, -inf);
    EXPECT_EQ(g.recall, f.recall);
    EXPECT_TRUE(std::signbit(g.specificity));
    EXPECT_EQ(g.auc, f.auc);
    EXPECT_EQ(g.train_ms, f.train_ms);
    EXPECT_EQ(g.infer_ms, f.infer_ms);
    ASSERT_EQ(g.history.size(), 2u);
    EXPECT_TRUE(std::isnan(g.history[0].mean_spike_rate));
    EXPECT_EQ(g.history[0].val_loss, f.history[0].val_loss);
    EXPECT_EQ(g.history[0].train_loss, 0.1f);
    EXPECT_EQ(g.history[0].epoch_ms, 12.5f);
    EXPECT_EQ(g.history[1].epoch, 2);
    EXPECT_EQ(g.history[1].val_loss, 3e-39f);
    EXPECT_EQ(g.history[1].mean_spike_rate, 0.3f);
    EXPECT_EQ(g.history[1].sops, 9007199254740993LL);
    const InferenceEnergy e = g.energy.value_or(InferenceEnergy{});
    EXPECT_EQ(e.nj, 0.1);
    EXPECT_EQ(e.ops_nj, 0.2);
    EXPECT_EQ(e.mem_nj, 0.3);
    EXPECT_EQ(e.nj_as_executed, 0.4);
    EXPECT_EQ(e.nj_sram8k, 0.5);
    EXPECT_EQ(e.nj_sram32k, 0.6);
    EXPECT_EQ(e.nj_sram1m, 0.7);
    EXPECT_EQ(e.fp_macs, 0.8);
    EXPECT_EQ(e.fp_adds, 0.9);
    EXPECT_EQ(e.accesses, 1.1);
    EXPECT_EQ(e.spikes, 1.2);
    ASSERT_EQ(g.test_layers.size(), 2u);
    EXPECT_EQ(g.test_layers[0].rate, 0.1);
    EXPECT_EQ(g.test_layers[1].silent_share, 1.0);
    const HiddenLayerScore h = g.hidden.value_or(HiddenLayerScore{});
    EXPECT_FALSE(h.eer.has_value());
    EXPECT_EQ(h.auc, std::optional<double>(0.3));
    EXPECT_EQ(h.zero_embeddings, 4u);
    const FoldSelection t = g.selection.value_or(FoldSelection{});
    ASSERT_EQ(t.extractors.size(), 2u);
    EXPECT_EQ(t.extractors[1].label, s.extractors[1].label);
    EXPECT_EQ(t.extractors[0].d_penalized, 0.1);
    EXPECT_TRUE(std::isnan(t.extractors[1].d_penalized));
    EXPECT_EQ(t.extractor_index, 1u);
    EXPECT_EQ(t.param_count, 99u);
    EXPECT_EQ(t.hidden_grid_index, std::optional<std::size_t>(0));
    EXPECT_EQ(t.fold_ms, s.fold_ms);
    ASSERT_EQ(t.grid.size(), 1u);
    EXPECT_EQ(t.grid[0].hidden_width, 8);
    EXPECT_EQ(t.grid[0].residual_blocks, 2);
    EXPECT_EQ(t.grid[0].learning_rate, 1e-3f);
    EXPECT_EQ(t.grid[0].weight_decay, 1e-4f);
    EXPECT_EQ(t.grid[0].param_count, 99u);
    EXPECT_EQ(t.grid[0].inner_eer, p.inner_eer);
    EXPECT_EQ(t.grid[0].mean_inner_eer, 0.2);
    EXPECT_EQ(t.grid[0].inner_eer_hidden, p.inner_eer_hidden);
    EXPECT_EQ(t.grid[0].mean_inner_eer_hidden, p.mean_inner_eer_hidden);
    std::filesystem::remove_all(checkpoint_dir());
}

TEST(PerFoldCheckpoint, RefusesTheFoldsOfAnotherRun)
{
    std::filesystem::remove_all(checkpoint_dir());
    const auto view = make_view();
    const auto cfg = per_fold_cfg("ann");
    const statistics::GenuineImpostorEERScorer scorer(1);
    const FoldCheckpoint checkpoint(checkpoint_dir(), "rev1");
    CandidateFeatureCache cache;
    (void) run_per_fold(view, cfg, scorer, nullptr, cache, 0, &checkpoint);
    const auto print = view_fingerprint(view);
    const FoldResult saved = checkpoint.load(cfg, print, 0).value_or(FoldResult{});
    ASSERT_FALSE(saved.model_path.empty());

    const FoldCheckpoint newer(checkpoint_dir(), "rev2");
    EXPECT_THROW((void) newer.load(cfg, print, 0), std::runtime_error) << "another code version";
    EXPECT_THROW((void) checkpoint.load(cfg, print + 1, 0), std::runtime_error) << "other data";
    ThesisConfig seeded = cfg;
    seeded.experiment.seed = cfg.experiment.seed + 1u;
    EXPECT_THROW((void) checkpoint.load(seeded, print, 0), std::runtime_error) << "another seed";

    // A record under another fold's name, a changed model, a torn record.
    std::filesystem::copy_file(checkpoint.path_for(cfg, 0), checkpoint.path_for(cfg, 7));
    EXPECT_THROW((void) checkpoint.load(cfg, print, 7), std::runtime_error);
    std::ofstream(saved.model_path, std::ios::app) << "x";
    EXPECT_THROW((void) checkpoint.load(cfg, print, 0), std::runtime_error);
    // Without its model the record is a copy cut short: the fold runs again. Of another run it is
    // still refused.
    std::filesystem::remove(saved.model_path);
    EXPECT_FALSE(checkpoint.load(cfg, print, 0).has_value());
    EXPECT_THROW((void) newer.load(cfg, print, 0), std::runtime_error);
    const auto path = checkpoint.path_for(cfg, 1);
    std::filesystem::resize_file(path, std::filesystem::file_size(path) / 2);
    EXPECT_THROW((void) checkpoint.load(cfg, print, 1), std::runtime_error);

    EXPECT_THROW(FoldCheckpoint("", "rev1"), std::invalid_argument);
    EXPECT_THROW(FoldCheckpoint(checkpoint_dir(), ""), std::invalid_argument);
    ::unsetenv("THESIS_FOLD_CHECKPOINT_REVISION");
    ::unsetenv("THESIS_FOLD_CHECKPOINT");
    EXPECT_FALSE(FoldCheckpoint::from_env().has_value());
    ::setenv("THESIS_FOLD_CHECKPOINT", checkpoint_dir().c_str(), 1);
    EXPECT_THROW((void) FoldCheckpoint::from_env(), std::invalid_argument) << "no revision";
    ::setenv("THESIS_FOLD_CHECKPOINT_REVISION", "rev1", 1);
    EXPECT_TRUE(FoldCheckpoint::from_env().has_value());
    ::unsetenv("THESIS_FOLD_CHECKPOINT_REVISION");
    ::unsetenv("THESIS_FOLD_CHECKPOINT");
    std::filesystem::remove_all(checkpoint_dir());
    std::filesystem::remove_all(results_dir());
}
