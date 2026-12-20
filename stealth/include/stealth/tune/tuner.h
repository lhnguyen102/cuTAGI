#pragma once

#include <filesystem>
#include <functional>
#include <map>
#include <string>

#include "stealth/kern/moment_gemm.h"

namespace stealth::tune {

enum class Op { kMomentGemmFwd, kMomentGemmBwdIn, kMomentGemmBwdPar };

// Which index of operand B is contiguous in memory.
enum class Layout { kRowMajor, kKMajor };

enum class DType { kFp32 };

struct OpKey {
    Op op;
    int M;
    int N;
    int K;
    Layout layout_b;
    DType dtype;
    int sm;  // GPU architecture, 86 = sm_86
    // Only Cfgs that add the terms one by one in index order. cuBLAS does not
    // document its order, so this excludes it too.
    bool no_split_k = false;
};

// $XDG_CACHE_HOME/tagi, or ~/.cache/tagi when that is not set.
std::filesystem::path default_cache_dir();

// Picks the fastest Cfg of an op and remembers it in <cache_dir>/sm<sm>.json.
// A change to the registry discards the file; after a change to the speed of a
// kernel, delete it. TAGI_TUNE=off, read by the constructor, makes every pick
// the default Cfg.
class Tuner {
   public:
    explicit Tuner(std::filesystem::path cache_dir = default_cache_dir());

    // run_candidate returns once the work is finished, and writes only scratch
    // outputs: it runs several times per Cfg, and only for an unknown key.
    kern::Cfg pick(const OpKey& key,
                   const std::function<void(const kern::Cfg&)>& run_candidate);

   private:
    using CfgNameByKey = std::map<std::string, std::string>;

    std::filesystem::path cache_file(int sm) const;
    CfgNameByKey& picks_for(int sm);

    bool enabled_;
    std::filesystem::path cache_dir_;
    std::map<int, CfgNameByKey> picks_by_sm_;
};

// The tuner all nets share: two tuners would overwrite each other's cache file.
Tuner& process_tuner();

}  // namespace stealth::tune
