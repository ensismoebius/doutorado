/**
 * @file src/experiments/thesis/lib/src/FoldCheckpoint.cpp
 * @brief FoldCheckpoint.hpp.
 */
#include "FoldCheckpoint.hpp"

#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <utility>
#include <vector>

#include "ThesisParameters.hpp"
#include "nlohmann/json.hpp"
#include "progress/ProgressManager.hpp"

namespace thesis
{

namespace
{

using nlohmann::json;

constexpr int kFormat = 2; // a change of FoldResult or of the names below

// JSON has no NaN or infinity (nlohmann writes null for both): they go as words. A finite double
// is written with enough digits to come back with the same bits; a float is one exactly.
auto number(double v) -> json
{
    if (std::isnan(v)) return "nan";
    if (std::isinf(v)) return v > 0 ? "inf" : "-inf";
    return v;
}

auto number(const json& j) -> double
{
    if (j.is_number()) return j.get<double>();
    const auto word = j.get<std::string>();
    if (word == "nan") return std::numeric_limits<double>::quiet_NaN();
    if (word == "inf") return std::numeric_limits<double>::infinity();
    if (word == "-inf") return -std::numeric_limits<double>::infinity();
    throw std::runtime_error("\"" + word + "\" is not a number");
}

auto real(const json& j) -> float
{
    return static_cast<float>(number(j));
}

auto maybe(const std::optional<double>& v) -> json
{
    return v ? number(*v) : json(nullptr);
}

auto maybe(const json& j) -> std::optional<double>
{
    if (j.is_null()) return std::nullopt;
    return number(j);
}

// The members of InferenceEnergy, once for writing and once for reading.
template <typename Energy, typename Visit>
void each_energy(Energy& e, const Visit& visit)
{
    visit("nj", e.nj);
    visit("ops_nj", e.ops_nj);
    visit("mem_nj", e.mem_nj);
    visit("nj_as_executed", e.nj_as_executed);
    visit("nj_sram8k", e.nj_sram8k);
    visit("nj_sram32k", e.nj_sram32k);
    visit("nj_sram1m", e.nj_sram1m);
    visit("fp_macs", e.fp_macs);
    visit("fp_adds", e.fp_adds);
    visit("accesses", e.accesses);
    visit("spikes", e.spikes);
}

// The plain numbers of FoldResult, likewise.
template <typename Fold, typename Visit>
void each_metric(Fold& f, const Visit& visit)
{
    visit("accuracy", f.accuracy);
    visit("eer", f.eer);
    visit("loss", f.loss);
    visit("f1", f.f1);
    visit("precision", f.precision);
    visit("recall", f.recall);
    visit("specificity", f.specificity);
    visit("auc", f.auc);
    visit("train_ms", f.train_ms);
    visit("infer_ms", f.infer_ms);
}

auto snorm_to_json(const SnormMetrics& s) -> json
{
    return {{"eer_snorm", number(s.eer_snorm)},
        {"auc_snorm", number(s.auc_snorm)},
        {"eer_znorm", number(s.eer_znorm)},
        {"eer_tnorm", number(s.eer_tnorm)},
        {"mean_cohort_score", number(s.mean_cohort_score)},
        {"constant_cohorts", s.constant_cohorts}};
}

auto snorm_from_json(const json& j) -> SnormMetrics
{
    return {number(j.at("eer_snorm")),
        number(j.at("auc_snorm")),
        number(j.at("eer_znorm")),
        number(j.at("eer_tnorm")),
        number(j.at("mean_cohort_score")),
        j.at("constant_cohorts").get<std::size_t>()};
}

auto grid_to_json(const GridPoint& p) -> json
{
    json inner = json::array();
    for (double e : p.inner_eer) inner.push_back(number(e));
    json inner_snorm = json::array();
    for (double e : p.inner_eer_snorm) inner_snorm.push_back(number(e));
    json hidden = json::array();
    for (const auto& e : p.inner_eer_hidden) hidden.push_back(maybe(e));
    return {{"hidden_width", p.hidden_width},
        {"residual_blocks", p.residual_blocks},
        {"learning_rate", number(p.learning_rate)},
        {"weight_decay", number(p.weight_decay)},
        {"param_count", p.param_count},
        {"inner_eer", inner},
        {"mean_inner_eer", number(p.mean_inner_eer)},
        {"inner_eer_snorm", inner_snorm},
        {"mean_inner_eer_snorm", number(p.mean_inner_eer_snorm)},
        {"inner_eer_hidden", hidden},
        {"mean_inner_eer_hidden", maybe(p.mean_inner_eer_hidden)}};
}

auto grid_from_json(const json& j) -> GridPoint
{
    GridPoint p;
    p.hidden_width = j.at("hidden_width").get<int>();
    p.residual_blocks = j.at("residual_blocks").get<int>();
    p.learning_rate = real(j.at("learning_rate"));
    p.weight_decay = real(j.at("weight_decay"));
    p.param_count = j.at("param_count").get<std::size_t>();
    for (const auto& e : j.at("inner_eer")) p.inner_eer.push_back(number(e));
    p.mean_inner_eer = number(j.at("mean_inner_eer"));
    for (const auto& e : j.at("inner_eer_snorm")) p.inner_eer_snorm.push_back(number(e));
    p.mean_inner_eer_snorm = number(j.at("mean_inner_eer_snorm"));
    for (const auto& e : j.at("inner_eer_hidden")) p.inner_eer_hidden.push_back(maybe(e));
    p.mean_inner_eer_hidden = maybe(j.at("mean_inner_eer_hidden"));
    return p;
}

auto selection_to_json(const FoldSelection& s) -> json
{
    json extractors = json::array();
    for (const auto& e : s.extractors)
        extractors.push_back({{"label", e.label}, {"d_penalized", number(e.d_penalized)}});
    json grid = json::array();
    for (const auto& p : s.grid) grid.push_back(grid_to_json(p));
    return {{"extractors", extractors},
        {"extractor_index", s.extractor_index},
        {"grid", grid},
        {"grid_index", s.grid_index},
        {"param_count", s.param_count},
        {"hidden_grid_index", s.hidden_grid_index ? json(*s.hidden_grid_index) : json(nullptr)},
        {"fold_ms", number(s.fold_ms)}};
}

auto selection_from_json(const json& j) -> FoldSelection
{
    FoldSelection s;
    for (const auto& e : j.at("extractors"))
        s.extractors.push_back({e.at("label").get<std::string>(), number(e.at("d_penalized"))});
    s.extractor_index = j.at("extractor_index").get<std::size_t>();
    for (const auto& p : j.at("grid")) s.grid.push_back(grid_from_json(p));
    s.grid_index = j.at("grid_index").get<std::size_t>();
    s.param_count = j.at("param_count").get<std::size_t>();
    if (!j.at("hidden_grid_index").is_null())
        s.hidden_grid_index = j.at("hidden_grid_index").get<std::size_t>();
    s.fold_ms = number(j.at("fold_ms"));
    return s;
}

auto fold_to_json(const FoldResult& f) -> json
{
    json j = {{"fold", f.fold}, {"model_path", f.model_path}};
    each_metric(f, [&j](const char* name, double v) { j[name] = number(v); });
    j["history"] = json::array();
    for (const auto& e : f.history)
        j["history"].push_back({{"epoch", e.epoch},
            {"train_loss", number(e.train_loss)},
            {"val_loss", number(e.val_loss)},
            {"epoch_ms", number(e.epoch_ms)},
            {"mean_spike_rate", number(e.mean_spike_rate)},
            {"sops", e.sops}});
    j["energy"] = nullptr;
    if (f.energy)
    {
        json e = json::object();
        each_energy(*f.energy, [&e](const char* name, double v) { e[name] = number(v); });
        j["energy"] = e;
    }
    j["test_layers"] = json::array();
    for (const auto& l : f.test_layers)
        j["test_layers"].push_back(
            {{"rate", number(l.rate)}, {"silent_share", number(l.silent_share)}});
    j["hidden"] = nullptr;
    if (f.hidden)
    {
        json he = nullptr;
        if (f.hidden->energy)
        {
            he = json::object();
            each_energy(
                *f.hidden->energy, [&he](const char* name, double v) { he[name] = number(v); });
        }
        j["hidden"] = {{"eer", maybe(f.hidden->eer)},
            {"auc", maybe(f.hidden->auc)},
            {"zero_embeddings", f.hidden->zero_embeddings},
            {"cohort_zero_embeddings", f.hidden->cohort_zero_embeddings},
            {"model_path", f.hidden->model_path},
            {"snorm", f.hidden->snorm ? snorm_to_json(*f.hidden->snorm) : json(nullptr)},
            {"energy", he}};
    }
    j["snorm"] = f.snorm ? snorm_to_json(*f.snorm) : json(nullptr);
    j["selection"] = f.selection ? selection_to_json(*f.selection) : json(nullptr);
    return j;
}

auto fold_from_json(const json& j) -> FoldResult
{
    FoldResult f;
    f.fold = j.at("fold").get<int>();
    f.model_path = j.at("model_path").get<std::string>();
    each_metric(f, [&j](const char* name, double& v) { v = number(j.at(name)); });
    for (const auto& e : j.at("history"))
    {
        nn::training::EpochResult r;
        r.epoch = e.at("epoch").get<int>();
        r.train_loss = real(e.at("train_loss"));
        r.val_loss = real(e.at("val_loss"));
        r.epoch_ms = real(e.at("epoch_ms"));
        r.mean_spike_rate = real(e.at("mean_spike_rate"));
        r.sops = e.at("sops").get<long long>();
        f.history.push_back(r);
    }
    if (const auto& e = j.at("energy"); !e.is_null())
    {
        InferenceEnergy energy;
        each_energy(energy, [&e](const char* name, double& v) { v = number(e.at(name)); });
        f.energy = energy;
    }
    for (const auto& l : j.at("test_layers"))
        f.test_layers.push_back({number(l.at("rate")), number(l.at("silent_share"))});
    if (const auto& h = j.at("hidden"); !h.is_null())
    {
        HiddenLayerScore hs{maybe(h.at("eer")),
            maybe(h.at("auc")),
            h.at("zero_embeddings").get<std::size_t>(),
            h.at("cohort_zero_embeddings").get<std::size_t>(),
            {},
            std::nullopt,
            h.at("model_path").get<std::string>()};
        if (const auto& sn = h.at("snorm"); !sn.is_null()) hs.snorm = snorm_from_json(sn);
        if (h.contains("energy") && !h.at("energy").is_null())
        {
            InferenceEnergy he;
            each_energy(
                he, [&h](const char* name, double& v) { v = number(h.at("energy").at(name)); });
            hs.energy = he;
        }
        f.hidden = hs;
    }
    if (const auto& sn = j.at("snorm"); !sn.is_null()) f.snorm = snorm_from_json(sn);
    if (const auto& s = j.at("selection"); !s.is_null()) f.selection = selection_from_json(s);
    return f;
}

/// FNV-1a 64 of a file's bytes; throws when it cannot be read.
auto file_hash(const std::string& path) -> std::uint64_t
{
    std::ifstream is(path, std::ios::binary);
    if (!is) throw std::runtime_error("FoldCheckpoint: cannot read the model file " + path);
    std::uint64_t h = 1469598103934665603ULL;
    for (std::istreambuf_iterator<char> it(is), end; it != end; ++it)
    {
        h ^= static_cast<unsigned char>(*it);
        h *= 1099511628211ULL;
    }
    return h;
}

} // namespace

auto fold_selection_from_text(const std::string& text) -> FoldSelection
{
    return selection_from_json(json::parse(text));
}

FoldCheckpoint::FoldCheckpoint(std::string dir, std::string revision)
    : dir_(std::move(dir)), revision_(std::move(revision))
{
    if (dir_.empty()) throw std::invalid_argument("FoldCheckpoint: empty directory");
    if (revision_.empty())
        throw std::invalid_argument(
            "FoldCheckpoint: empty revision; without one a run could go on from folds of another "
            "code version");
}

auto FoldCheckpoint::from_env() -> std::optional<FoldCheckpoint>
{
    const char* dir = std::getenv("THESIS_FOLD_CHECKPOINT");
    if (dir == nullptr || dir[0] == '\0') return std::nullopt;
    const char* rev = std::getenv("THESIS_FOLD_CHECKPOINT_REVISION");
    if (rev == nullptr || rev[0] == '\0')
        throw std::invalid_argument(
            "FoldCheckpoint: THESIS_FOLD_CHECKPOINT is set but THESIS_FOLD_CHECKPOINT_REVISION is "
            "not; set it to the deploy's revision label (thesis_gridunesp.sbatch does)");
    return FoldCheckpoint(dir, rev);
}

auto FoldCheckpoint::path_for(const ThesisConfig& cfg, int fold) const -> std::string
{
    return (std::filesystem::path(dir_) / cfg.experiment.run_tag.get() /
            ("fold_" + std::to_string(fold) + ".json"))
        .string();
}

auto FoldCheckpoint::identity(const ThesisConfig& cfg, std::uint64_t view_fingerprint) const
    -> std::string
{
    std::ostringstream oss;
    oss << "revision=" << revision_ << "\nview=" << std::hex << view_fingerprint
        << "\ncompiled_constants=" << thesis::params::kCompiledConstants
        << "\nconfig=" << cfg.declared_json().dump();
    return oss.str();
}

auto FoldCheckpoint::load(const ThesisConfig& cfg, std::uint64_t view_fingerprint, int fold) const
    -> std::optional<FoldResult>
{
    const std::string path = path_for(cfg, fold);
    if (!std::filesystem::exists(path)) return std::nullopt;
    const auto refused = [&path](const std::string& why)
    {
        return std::runtime_error(
            "FoldCheckpoint: " + path + " " + why + "; delete its folder to run every fold again");
    };
    std::ifstream is(path);
    if (!is) throw refused("cannot be opened");
    FoldResult result;
    std::string stored;
    std::uint64_t model_hash = 0;
    try
    {
        const json j = json::parse(is);
        if (j.at("format").get<int>() != kFormat) throw std::runtime_error("another format");
        stored = j.at("identity").get<std::string>();
        model_hash = j.at("model_hash").get<std::uint64_t>();
        result = fold_from_json(j.at("result"));
    }
    catch (const std::exception& e)
    {
        throw refused(std::string("cannot be read (") + e.what() + ")");
    }
    if (const std::string expected = identity(cfg, view_fingerprint); stored != expected)
        throw refused(
            "is of another run:\n  stored:   " + stored + "\n  expected: " + expected + "\n");
    if (result.fold != fold) throw refused("holds fold " + std::to_string(result.fold));
    if (result.model_path.empty()) return result;
    // The model is written before the record, so a record without one is a copy that was cut short
    // on its way home: the fold is not all here, and it runs again like any unfinished one.
    if (!std::filesystem::exists(result.model_path))
    {
        nn::progress::ProgressManager::instance().log("[Thesis] " + path +
                                                      " came without its model file " +
                                                      result.model_path + ": the fold runs again");
        return std::nullopt;
    }
    if (file_hash(result.model_path) != model_hash)
        throw refused("does not match its model file " + result.model_path);
    return result;
}

void FoldCheckpoint::save(
    const ThesisConfig& cfg, std::uint64_t view_fingerprint, const FoldResult& fold) const
{
    const std::string path = path_for(cfg, fold.fold);
    std::filesystem::create_directories(std::filesystem::path(path).parent_path());
    const json j = {{"format", kFormat},
        {"identity", identity(cfg, view_fingerprint)},
        {"model_hash", fold.model_path.empty() ? std::uint64_t{0} : file_hash(fold.model_path)},
        {"result", fold_to_json(fold)}};
    const std::string tmp = path + ".tmp";
    {
        std::ofstream os(tmp, std::ios::trunc);
        if (!os) throw std::runtime_error("FoldCheckpoint: cannot open " + tmp);
        os << j.dump(1) << '\n';
        os.flush();
        if (!os) throw std::runtime_error("FoldCheckpoint: writing " + tmp + " failed");
    }
    std::filesystem::rename(tmp, path);
}

void FoldCheckpoint::discard(const ThesisConfig& cfg) const
{
    std::filesystem::remove_all(std::filesystem::path(dir_) / cfg.experiment.run_tag.get());
}

} // namespace thesis
