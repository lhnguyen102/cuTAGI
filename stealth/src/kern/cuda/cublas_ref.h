#pragma once

#include "stealth/moments_view.h"
#include "stealth/stream.h"
#include "stealth/workspace.h"

namespace stealth::kern::cuda {

// The legacy method, one cuBLAS call per matrix product:
//   out.mu  = left.mu right.mu^T
//   out.var = left.var (right.mu^2 + right.var)^T + left.mu^2 right.var^T
// left: (rows, depth), right: (cols, depth), each contiguous along one of its
// indices. At least one has a variance; null means zero.
void contract_cublas(const MomentsView& left, const MomentsView& right,
                     const MomentsView& out, Workspace& workspace,
                     Stream stream);

}  // namespace stealth::kern::cuda
