/**
 * @file src/experiments/thesis/tools/thesis_dump_folds.cpp
 * @brief Dump exact outer fold train/enrol/probe indices using thesis's own outer_fold_rows().
 *
 * Used by scripts/pipeline/thesis/19_thesis_ubm_reference.py so the GMM-UBM external voice
 * reference evaluates the exact same speaker-disjoint outer folds, enrolment recordings, and
 * probe lists as the thesis C++ program (never re-implementing the shuffle in Python).
 *
 * "samples" says WHICH recording each index is: speaker, text, length and CRC-32 of the voice. The
 * Python side reads the recordings from the base by itself, and an index means nothing if the two
 * programs read them in another order (they did until 2026-12-28: Coretto was sorted by the trial
 * number, which repeats from one speaker to the next).
 *
 * Usage:
 *   thesis_dump_folds --config <profile.json> --out <folds.json>
 */

#include <zlib.h>

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>
#include <vector>

#include "ThesisConfig.hpp"
#include "ThesisDataset.hpp"
#include "ThesisPerFold.hpp"

int main(int argc, char** argv)
{
    try
    {
        std::string config_path;
        std::string out_path;
        for (int i = 1; i < argc; ++i)
        {
            const std::string arg = argv[i];
            if (arg == "--config" && i + 1 < argc)
                config_path = argv[++i];
            else if (arg == "--out" && i + 1 < argc)
                out_path = argv[++i];
            else
                throw std::invalid_argument("Unknown argument: " + arg);
        }
        if (config_path.empty() || out_path.empty())
        {
            std::cerr << "Usage: thesis_dump_folds --config <profile.json> --out <folds.json>\n";
            return 2;
        }

        const auto cfg = thesis::ThesisConfig::from_file(config_path);
        cfg.validate();
        const auto view = thesis::load_dataset(cfg.dataset);

        const int repeats = cfg.experiment.repeats.get();
        const std::uint32_t base_seed = cfg.experiment.seed.get();
        const std::string text_short =
            cfg.classifier.text_mode.get() == "independent" ? "indep" : "dep";

        nlohmann::json folds_json = nlohmann::json::array();
        for (int rep = 0; rep < repeats; ++rep)
        {
            thesis::ThesisConfig rep_cfg = cfg;
            rep_cfg.experiment.seed = base_seed + static_cast<std::uint32_t>(rep);
            const auto outer = thesis::outer_fold_rows(view.samples, rep_cfg);

            for (std::size_t f = 0; f < outer.size(); ++f)
            {
                const auto& r = outer[f];
                // Enrolment = first occurrence per test speaker in ascending test index order
                // (matches GenuineImpostorEERScorer(n_enroll=1)).
                std::map<std::string, std::size_t> enrol_idx;
                std::vector<std::size_t> probe_idx;
                for (std::size_t idx : r.test)
                {
                    const std::string sp = std::to_string(view.samples[idx].subject_id);
                    if (enrol_idx.find(sp) == enrol_idx.end())
                        enrol_idx[sp] = idx;
                    else
                        probe_idx.push_back(idx);
                }
                folds_json.push_back({
                    {"source", cfg.dataset.source.get()},
                    {"text", text_short},
                    {"repeat", rep},
                    {"fold", static_cast<int>(f)},
                    {"seed", rep_cfg.experiment.seed.get()},
                    {"train_idx", r.train},
                    {"test_idx", r.test},
                    {"enrol_idx", enrol_idx},
                    {"probe_idx", probe_idx},
                });
            }
        }

        nlohmann::json samples_json = nlohmann::json::array();
        for (const auto& s : view.samples)
        {
            const auto values =
                static_cast<std::size_t>(s.audio.rows()) * static_cast<std::size_t>(s.audio.cols());
            // One recording is a few seconds of voice: far below the 4 GiB a uInt holds.
            const auto crc = ::crc32(0L,
                reinterpret_cast<const Bytef*>(s.audio.data_ptr()),
                static_cast<uInt>(values * sizeof(float)));
            samples_json.push_back({{"subject_id", s.subject_id},
                {"text", s.text_phrase},
                {"voice_values", values},
                {"voice_crc32", static_cast<std::uint32_t>(crc)}});
        }

        nlohmann::json doc = {
            {"source", cfg.dataset.source.get()},
            {"modality", cfg.dataset.modality.get()},
            {"text", text_short},
            {"seed_rule", cfg.experiment.seed_rule.get()},
            {"n_samples", view.samples.size()},
            {"n_subjects", view.n_subjects},
            {"samples", std::move(samples_json)},
            {"folds", std::move(folds_json)},
        };
        const std::filesystem::path p(out_path);
        if (p.has_parent_path()) std::filesystem::create_directories(p.parent_path());
        std::ofstream out(p);
        if (!out.is_open()) throw std::runtime_error("Cannot write " + out_path);
        out << doc.dump(2) << "\n";
        std::cout << "[thesis_dump_folds] wrote " << doc["folds"].size() << " fold(s) -> "
                  << out_path << "\n";
        return 0;
    }
    catch (const std::exception& e)
    {
        std::cerr << "[thesis_dump_folds] ERROR: " << e.what() << "\n";
        return 1;
    }
}
