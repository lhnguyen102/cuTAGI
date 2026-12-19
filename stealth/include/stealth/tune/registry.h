#pragma once

#include <string>

#include "stealth/kern/moment_gemm.h"

namespace stealth::tune {

// Candidates of the three MomentGemm ops; the kernel is compiled for each tile
// listed here. The first one is the default. Wide tiles share loads between
// more outputs, small tiles and split-K give short outputs more blocks.
// clang-format off
inline constexpr kern::Cfg kMomentGemmCfgs[] = {
    kern::Cfg{},      {128, 64, 8, 2},  {128, 64, 8, 4},
    {128, 128, 8, 1},
    {64, 64, 16, 1},  {64, 64, 16, 2},  {64, 64, 16, 4},
    {64, 32, 8, 1},   {64, 32, 8, 2},   {64, 32, 8, 4},
    kern::kCublasCfg,
};
// clang-format on

inline std::string cfg_name(const kern::Cfg& cfg) {
    if (cfg.use_cublas) {
        return "cublas";
    }
    const std::string tile = std::to_string(cfg.tile_rows) + "x" +
                             std::to_string(cfg.tile_cols) + "x" +
                             std::to_string(cfg.tile_depth);
    return cfg.split_k == 1 ? tile
                            : tile + "_split" + std::to_string(cfg.split_k);
}

}  // namespace stealth::tune
