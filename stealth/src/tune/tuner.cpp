#include "stealth/tune/tuner.h"

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <limits>
#include <regex>
#include <system_error>
#include <utility>
#include <vector>

#include "stealth/tune/registry.h"

namespace stealth::tune {
namespace {

// The minimum must come from a run without interference. With 3 runs, 13 of 600
// picks were wrong while another process used the GPU; with 10 runs, none.
constexpr int kTimedRuns = 10;

const char* dtype_name(DType dtype) {
    switch (dtype) {
        case DType::kFp32:
            return "fp32";
    }
    return "";
}

std::string key_name(const OpKey& key) {
    const char* op = key.op == Op::kMomentGemmFwd     ? "fwd"
                     : key.op == Op::kMomentGemmBwdIn ? "bwd_in"
                                                      : "bwd_par";
    const char* layout_b =
        key.layout_b == Layout::kRowMajor ? "row_major" : "k_major";
    return std::string(op) + " M=" + std::to_string(key.M) +
           " N=" + std::to_string(key.N) + " K=" + std::to_string(key.K) +
           " B=" + layout_b + " " + dtype_name(key.dtype) +
           (key.no_split_k ? " no_split_k" : "");
}

std::vector<kern::Cfg> candidates(const OpKey& key) {
    std::vector<kern::Cfg> cfgs;
    for (const kern::Cfg& cfg : kMomentGemmCfgs) {
        if (!key.no_split_k || (cfg.split_k == 1 && !cfg.use_cublas)) {
            cfgs.push_back(cfg);
        }
    }
    return cfgs;
}

double run_ms(const kern::Cfg& cfg,
              const std::function<void(const kern::Cfg&)>& run_candidate) {
    const auto begin = std::chrono::steady_clock::now();
    run_candidate(cfg);
    const std::chrono::duration<double, std::milli> elapsed =
        std::chrono::steady_clock::now() - begin;
    return elapsed.count();
}

kern::Cfg fastest(const std::vector<kern::Cfg>& cfgs,
                  const std::function<void(const kern::Cfg&)>& run_candidate) {
    for (const kern::Cfg& cfg : cfgs) {
        run_candidate(cfg);
    }
    std::vector<double> best_ms(cfgs.size(),
                                std::numeric_limits<double>::infinity());
    // Rounds over all candidates, so that a change of the GPU clock does not
    // favour the ones timed last.
    for (int run = 0; run < kTimedRuns; run++) {
        for (size_t i = 0; i < cfgs.size(); i++) {
            best_ms[i] = std::min(best_ms[i], run_ms(cfgs[i], run_candidate));
        }
    }
    const auto best = std::min_element(best_ms.begin(), best_ms.end());
    return cfgs[best - best_ms.begin()];
}

constexpr const char* kRegistryEntry = "registry";

std::string registry_names() {
    std::string names;
    for (const kern::Cfg& cfg : kMomentGemmCfgs) {
        names += (names.empty() ? "" : " ") + cfg_name(cfg);
    }
    return names;
}

// The cache is one flat JSON object of strings without escapes. Picks made from
// another registry are dropped: a Cfg added since could be faster.
std::map<std::string, std::string> read_cache(
    const std::filesystem::path& path) {
    std::ifstream file(path);
    const std::string text(std::istreambuf_iterator<char>(file), {});
    const std::regex entry("\"([^\"]*)\"\\s*:\\s*\"([^\"]*)\"");
    std::map<std::string, std::string> entries;
    for (std::sregex_iterator it(text.begin(), text.end(), entry), end;
         it != end; ++it) {
        entries[(*it)[1]] = (*it)[2];
    }
    if (entries[kRegistryEntry] != registry_names()) {
        entries = {{kRegistryEntry, registry_names()}};
    }
    return entries;
}

// A failed write is not an error: the next process times the key again.
void write_cache(const std::filesystem::path& path,
                 const std::map<std::string, std::string>& entries) {
    std::error_code ignored;
    std::filesystem::create_directories(path.parent_path(), ignored);
    std::ofstream file(path);
    file << "{";
    const char* separator = "\n";
    for (const auto& [key, cfg] : entries) {
        file << separator << "  \"" << key << "\": \"" << cfg << "\"";
        separator = ",\n";
    }
    file << "\n}\n";
}

}  // namespace

std::filesystem::path default_cache_dir() {
    if (const char* cache_home = std::getenv("XDG_CACHE_HOME");
        cache_home != nullptr && *cache_home != '\0') {
        return std::filesystem::path(cache_home) / "tagi";
    }
    const char* home = std::getenv("HOME");
    return std::filesystem::path(home != nullptr ? home : ".") / ".cache" /
           "tagi";
}

Tuner::Tuner(std::filesystem::path cache_dir)
    : cache_dir_(std::move(cache_dir)) {
    const char* tune = std::getenv("TAGI_TUNE");
    enabled_ = tune == nullptr || std::string(tune) != "off";
}

kern::Cfg Tuner::pick(
    const OpKey& key,
    const std::function<void(const kern::Cfg&)>& run_candidate) {
    if (!enabled_) {
        return {};
    }
    const std::vector<kern::Cfg> cfgs = candidates(key);
    CfgNameByKey& picks = picks_for(key.sm);
    const auto pick = picks.find(key_name(key));
    if (pick != picks.end()) {
        for (const kern::Cfg& cfg : cfgs) {
            if (cfg_name(cfg) == pick->second) {
                return cfg;
            }
        }
    }
    const kern::Cfg cfg = fastest(cfgs, run_candidate);
    picks[key_name(key)] = cfg_name(cfg);
    write_cache(cache_file(key.sm), picks);
    return cfg;
}

Tuner& process_tuner() {
    static Tuner tuner;
    return tuner;
}

std::filesystem::path Tuner::cache_file(int sm) const {
    return cache_dir_ / ("sm" + std::to_string(sm) + ".json");
}

Tuner::CfgNameByKey& Tuner::picks_for(int sm) {
    const auto [picks, is_new] = picks_by_sm_.try_emplace(sm);
    if (is_new) {
        picks->second = read_cache(cache_file(sm));
    }
    return picks->second;
}

}  // namespace stealth::tune
