#pragma once

struct CUstream_st;

namespace stealth {

// The same type as cudaStream_t, named here without the CUDA headers because
// the CPU adapter must compile without them. Null is the default stream.
using Stream = CUstream_st*;

}  // namespace stealth
