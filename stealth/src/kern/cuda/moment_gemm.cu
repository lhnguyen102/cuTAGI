#include <cute/tensor.hpp>
#include <iterator>
#include <stdexcept>
#include <string>
#include <utility>

#include "cublas_ref.h"
#include "elementwise.cuh"
#include "stealth/cuda_check.h"
#include "stealth/kern/moment_gemm.h"
#include "stealth/tune/registry.h"

// All three ops are one contraction over `depth` with independent factors:
//   out.mu  = left.mu right.mu
//   out.var = left.var (right.mu^2 + right.var) + left.mu^2 right.var
// The backward ops are the cases where one factor has no variance. Op::finish
// then adds the bias (forward) or scales by the prior variance (bwd_par).
namespace stealth::kern::cuda {
namespace {

constexpr int kStages = 2;

__host__ __device__ MatrixLayout row_vector(int size) {
    return {1, size, static_cast<size_t>(size), 1};
}

using Mma = decltype(cute::make_tiled_mma(
    cute::UniversalFMA<float, float, float>{},
    cute::Layout<cute::Shape<cute::_16, cute::_16, cute::_1>>{}));
constexpr int kNumThreads = decltype(cute::size(Mma{}))::value;

// Which threads of a warp load which elements, so that a warp reads contiguous
// global memory. Both orders are correct for any strides.
using DepthContiguous = cute::Layout<cute::Shape<cute::_32, cute::_8>,
                                     cute::Stride<cute::_8, cute::_1>>;
using FreeContiguous = cute::Layout<cute::Shape<cute::_32, cute::_8>>;

template <class WarpLayout>
using TileLoad = decltype(cute::make_tiled_copy(
    cute::Copy_Atom<cute::SM80_CP_ASYNC_CACHEALWAYS_ZFILL<float>, float>{},
    WarpLayout{}, cute::Layout<cute::Shape<cute::_1, cute::_1>>{}));

// (free, depth, stage) -> shared memory index. Padding the free dimension by 4
// puts the 4 x 8 elements a depth-contiguous warp writes in 32 distinct banks.
template <class TileFree, class TileDepth>
using TileLayout = decltype(cute::make_layout(
    cute::make_shape(TileFree{}, TileDepth{}, cute::Int<kStages>{}),
    cute::make_stride(cute::_1{}, TileFree{} + cute::_4{},
                      (TileFree{} + cute::_4{}) * TileDepth{})));

template <class TileFree, class TileDepth>
struct MomentsTile {
    using Layout = TileLayout<TileFree, TileDepth>;
    float mu[cute::cosize_v<Layout>];
    float var[cute::cosize_v<Layout>];
};

template <class T>
__device__ auto matrix_tensor(T* data, const MatrixLayout& layout) {
    return cute::make_tensor(
        cute::make_gmem_ptr(data), cute::make_shape(layout.rows, layout.cols),
        cute::make_stride(layout.row_stride, layout.col_stride));
}

// One thread's share of loading one factor (free, depth) into shared memory.
template <class TileFree, class TileDepth, class WarpLayout, bool kHasVar>
struct FactorLoader {
    MomentsView factor;
    MomentsTile<TileFree, TileDepth>& tile;
    int free_index;

    __device__ void load(int depth_index, int stage) const {
        load_array(factor.mu, tile.mu, depth_index, stage);
        if constexpr (kHasVar) {
            load_array(factor.var, tile.var, depth_index, stage);
        }
    }

   private:
    __device__ void load_array(const float* gmem, float* smem, int depth_index,
                               int stage) const {
        using namespace cute;
        const auto tiler = make_shape(TileFree{}, TileDepth{});
        const auto tile_coord = make_coord(free_index, depth_index);
        const auto shape = make_shape(factor.layout.rows, factor.layout.cols);

        const TileLoad<WarpLayout> tile_load;
        const auto thread_load = tile_load.get_slice(threadIdx.x);
        Tensor src = thread_load.partition_S(
            local_tile(matrix_tensor(gmem, factor.layout), tiler, tile_coord));
        Tensor coord = thread_load.partition_S(
            local_tile(make_identity_tensor(shape), tiler, tile_coord));
        Tensor smem_tiles =
            make_tensor(make_smem_ptr(smem), TileLayout<TileFree, TileDepth>{});
        Tensor dst = thread_load.partition_D(smem_tiles(_, _, stage));

        // Elements past the matrix edge are zero, so they add nothing.
        Tensor in_bounds = lazy::transform(
            coord, [&](const auto& c) { return elem_less(c, shape); });
        copy_if(tile_load, in_bounds, src, dst);
    }
};

// Block z computes part z of gridDim.z of the sum over depth. With one part it
// writes the finished output, else its raw sums to the z-th matrix of `out`.
template <class TileRows, class TileCols, class TileDepth, class Op>
__global__ __launch_bounds__(kNumThreads) void moment_gemm_kernel(
    MomentsView left, MomentsView right, MomentsView out, Op op) {
    using namespace cute;

    // tiles in shared memory, kStages slots each
    __shared__ MomentsTile<TileRows, TileDepth> left_tile;
    __shared__ MomentsTile<TileCols, TileDepth> right_tile;
    // output tile of this block
    const int row_tile = blockIdx.x;
    const int col_tile = blockIdx.y;
    const FactorLoader<TileRows, TileDepth, typename Op::LeftWarpLayout,
                       Op::kLeftHasVar>
        left_loader{left, left_tile, row_tile};
    const FactorLoader<TileCols, TileDepth, typename Op::RightWarpLayout,
                       Op::kRightHasVar>
        right_loader{right, right_tile, col_tile};

    // elements of this thread in each tile
    const Mma mma;
    const auto thread_mma = mma.get_slice(threadIdx.x);
    const auto left_fragment = [&](float* smem) {
        return thread_mma.partition_A(make_tensor(
            make_smem_ptr(smem), TileLayout<TileRows, TileDepth>{}));
    };
    const auto right_fragment = [&](float* smem) {
        return thread_mma.partition_B(make_tensor(
            make_smem_ptr(smem), TileLayout<TileCols, TileDepth>{}));
    };
    Tensor smem_left_mu = left_fragment(left_tile.mu);
    Tensor smem_left_var = left_fragment(left_tile.var);
    Tensor smem_right_mu = right_fragment(right_tile.mu);
    Tensor smem_right_var = right_fragment(right_tile.var);

    const auto out_fragment = [&](const auto& matrix) {
        return thread_mma.partition_C(
            local_tile(matrix, make_shape(TileRows{}, TileCols{}),
                       make_coord(row_tile, col_tile)));
    };
    // part of sum, output of this thread
    const int part = blockIdx.z;
    const int num_parts = gridDim.z;
    const size_t part_offset = part * out.layout.size();
    const auto out_shape = make_shape(out.layout.rows, out.layout.cols);
    Tensor gmem_mu =
        out_fragment(matrix_tensor(out.mu + part_offset, out.layout));
    Tensor gmem_var =
        out_fragment(matrix_tensor(out.var + part_offset, out.layout));
    Tensor out_coord = out_fragment(make_identity_tensor(out_shape));

    // sums in registers
    Tensor sum_mu = mma.make_fragment_C(gmem_mu);
    Tensor sum_var = mma.make_fragment_C(gmem_var);
    clear(sum_mu);
    clear(sum_var);

    // depth tiles of this part
    const int num_depth_tiles = ceil_div(left.layout.cols, TileDepth{});
    const int first_tile = num_depth_tiles * part / num_parts;
    const int end_tile = num_depth_tiles * (part + 1) / num_parts;
    // start load, do not wait
    const auto load_tile = [&](int depth_index) {
        if (depth_index < end_tile) {
            left_loader.load(depth_index, depth_index % kStages);
            right_loader.load(depth_index, depth_index % kStages);
        }
        cp_async_fence();
    };
    const auto square = [](float x) { return x * x; };

    for (int i = 0; i < kStages - 1; i++) {
        load_tile(first_tile + i);
    }
    for (int i = first_tile; i < end_tile; i++) {
        // Tile i has landed, and every thread is done with tile i - 1, whose
        // stage the next load overwrites.
        cp_async_wait<kStages - 2>();
        __syncthreads();
        load_tile(i + kStages - 1);

        // add tile i to sums
        const int stage = i % kStages;
        CUTE_UNROLL
        for (int k = 0; k < TileDepth{}; k++) {
            Tensor left_mu = make_fragment_like(smem_left_mu(_, _, k, stage));
            Tensor right_mu = make_fragment_like(smem_right_mu(_, _, k, stage));
            copy(smem_left_mu(_, _, k, stage), left_mu);
            copy(smem_right_mu(_, _, k, stage), right_mu);
            // mu += left.mu * right.mu
            gemm(mma, left_mu, right_mu, sum_mu);

            Tensor right_second_moment = make_fragment_like(right_mu);
            transform(right_mu, right_second_moment, square);
            if constexpr (Op::kRightHasVar) {
                Tensor right_var = make_fragment_like(right_mu);
                copy(smem_right_var(_, _, k, stage), right_var);
                transform(right_second_moment, right_var, right_second_moment,
                          plus{});
                Tensor left_mu_squared = make_fragment_like(left_mu);
                transform(left_mu, left_mu_squared, square);
                // var += left.mu^2 * right.var
                gemm(mma, left_mu_squared, right_var, sum_var);
            }
            if constexpr (Op::kLeftHasVar) {
                Tensor left_var = make_fragment_like(left_mu);
                copy(smem_left_var(_, _, k, stage), left_var);
                // var += left.var * (right.mu^2 + right.var)
                gemm(mma, left_var, right_second_moment, sum_var);
            }
        }
    }

    // finish and write, skip elements past matrix edge
    CUTE_UNROLL
    for (int i = 0; i < size(sum_mu); i++) {
        const auto coord = out_coord(i);
        if (elem_less(coord, out_shape)) {
            if (num_parts == 1) {
                op.finish(get<0>(coord), get<1>(coord), sum_mu(i), sum_var(i));
            }
            gmem_mu(i) = sum_mu(i);
            gmem_var(i) = sum_var(i);
        }
    }
}

// Adds num_parts dense matrices of raw sums in part order and finishes the
// result. `parts` may be `out` itself when there is one part.
template <class Op>
__global__ void finish_parts_kernel(MomentsView parts, int num_parts,
                                    MomentsView out, Op op) {
    const size_t part_size = out.layout.size();
    for_each_element(out.layout, [&](int row, int col) {
        const size_t in_part = parts.layout(row, col);
        float mu = parts.mu[in_part];
        float var = parts.var[in_part];
        for (int part = 1; part < num_parts; part++) {
            mu += parts.mu[in_part + part * part_size];
            var += parts.var[in_part + part * part_size];
        }
        op.finish(row, col, mu, var);
        const size_t i = out.layout(row, col);
        out.mu[i] = mu;
        out.var[i] = var;
    });
}

__global__ void bwd_bias_kernel(MomentsDeltaView dz, const float* bias_var,
                                MomentsDelta dbias) {
    for_each_element(row_vector(dz.layout.cols), [&](int, int n) {
        float sum_dmu = 0.0f;
        float sum_dvar = 0.0f;
        for (int m = 0; m < dz.layout.rows; m++) {
            sum_dmu += dz.dmu[dz.layout(m, n)];
            sum_dvar += dz.dvar[dz.layout(m, n)];
        }
        dbias.dmu[n] = bias_var[n] * sum_dmu;
        dbias.dvar[n] = bias_var[n] * bias_var[n] * sum_dvar;
    });
}

struct Forward {
    static constexpr bool kLeftHasVar = true;
    static constexpr bool kRightHasVar = true;
    using LeftWarpLayout = DepthContiguous;
    using RightWarpLayout = DepthContiguous;
    GemmEpi epi;

    __device__ void finish(int, int n, float& mu, float& var) const {
        if (epi.bias_mu != nullptr) {
            mu += epi.bias_mu[n];
            var += epi.bias_var[n];
        }
    }
    bool changes_sum() const { return epi.bias_mu != nullptr; }
};

struct BackwardInput {
    static constexpr bool kLeftHasVar = true;
    static constexpr bool kRightHasVar = false;
    using LeftWarpLayout = DepthContiguous;
    using RightWarpLayout = FreeContiguous;

    __device__ void finish(int, int, float&, float&) const {}
    bool changes_sum() const { return false; }
};

struct BackwardParam {
    static constexpr bool kLeftHasVar = false;
    static constexpr bool kRightHasVar = true;
    using LeftWarpLayout = FreeContiguous;
    using RightWarpLayout = FreeContiguous;
    const float* var_b;
    MatrixLayout layout_b;

    __device__ void finish(int k, int n, float& dmu, float& dvar) const {
        const float var = matrix_tensor(var_b, layout_b)(k, n);
        dmu *= var;
        dvar *= var * var;
    }
    bool changes_sum() const { return true; }
};

template <class Op>
void finish_parts(MomentsView parts, int num_parts, MomentsView out, Op op,
                  Stream stream, const char* caller) {
    finish_parts_kernel<<<elementwise_blocks(out.layout), kElementwiseThreads,
                          0, stream>>>(parts, num_parts, out, op);
    check_cuda(cudaGetLastError(), caller);
}

template <int kTileRows, int kTileCols, int kTileDepth, class Op>
void launch_tile(MomentsView left, MomentsView right, MomentsView out,
                 int num_parts, Op op, Stream stream, const char* caller) {
    const dim3 grid(cute::ceil_div(out.layout.rows, kTileRows),
                    cute::ceil_div(out.layout.cols, kTileCols), num_parts);
    moment_gemm_kernel<cute::Int<kTileRows>, cute::Int<kTileCols>,
                       cute::Int<kTileDepth>>
        <<<grid, kNumThreads, 0, stream>>>(left, right, out, op);
    check_cuda(cudaGetLastError(), caller);
}

// Launches the kernel compiled for cfg's tile, one per tile in the registry.
template <class Op, size_t... kIndex>
void launch_cute(const Cfg& cfg, MomentsView left, MomentsView right,
                 MomentsView out, Op op, Stream stream, const char* caller,
                 std::index_sequence<kIndex...>) {
    const auto try_launch = [&](auto index) {
        constexpr Cfg kCfg = tune::kMomentGemmCfgs[decltype(index)::value];
        if constexpr (kCfg.use_cublas) {
            return false;
        } else {
            const bool matches = cfg.tile_rows == kCfg.tile_rows &&
                                 cfg.tile_cols == kCfg.tile_cols &&
                                 cfg.tile_depth == kCfg.tile_depth;
            if (matches) {
                launch_tile<kCfg.tile_rows, kCfg.tile_cols, kCfg.tile_depth>(
                    left, right, out, cfg.split_k, op, stream, caller);
            }
            return matches;
        }
    };
    if (!(try_launch(std::integral_constant<size_t, kIndex>{}) || ...)) {
        throw std::invalid_argument(std::string(caller) +
                                    ": no kernel for tile " +
                                    tune::cfg_name(cfg));
    }
}

// left: (rows, depth), right: (cols, depth), out: (rows, cols).
template <class Op>
void launch(MomentsView left, MomentsView right, MomentsView out, Op op,
            const Cfg& cfg, Workspace& workspace, Stream stream,
            const char* caller) {
    if (cfg.use_cublas) {
        left.var = Op::kLeftHasVar ? left.var : nullptr;
        right.var = Op::kRightHasVar ? right.var : nullptr;
        contract_cublas(left, right, out, workspace, stream);
        if (op.changes_sum()) {
            finish_parts(out, 1, out, op, stream, caller);
        }
        return;
    }
    const std::make_index_sequence<std::size(tune::kMomentGemmCfgs)> indices;
    if (cfg.split_k == 1) {
        launch_cute(cfg, left, right, out, op, stream, caller, indices);
        return;
    }
    const size_t parts_size = out.layout.size() * cfg.split_k;
    float* parts_mu = workspace.reserve(2 * parts_size);
    const MomentsView parts{parts_mu, parts_mu + parts_size,
                            dense_like(out.layout)};
    launch_cute(cfg, left, right, parts, op, stream, caller, indices);
    finish_parts(parts, cfg.split_k, out, op, stream, caller);
}

MomentsView transposed(const MomentsView& x) {
    return {x.mu, x.var, stealth::transposed(x.layout)};
}

MomentsView as_moments(const MomentsDeltaView& x) {
    return {x.dmu, x.dvar, x.layout};
}

}  // namespace

void moment_gemm_fwd(MomentsView a, MomentsView b, MomentsView z, GemmEpi epi,
                     const Cfg& cfg, Workspace& workspace, Stream stream) {
    launch(a, transposed(b), z, Forward{epi}, cfg, workspace, stream,
           "moment_gemm_fwd");
}

void moment_gemm_bwd_in(MomentsDeltaView dz, MomentsView b, MomentsDeltaView da,
                        const Cfg& cfg, Workspace& workspace, Stream stream) {
    launch(as_moments(dz), b, as_moments(da), BackwardInput{}, cfg, workspace,
           stream, "moment_gemm_bwd_in");
}

void moment_gemm_bwd_par(MomentsView a, MomentsDeltaView dz, MomentsView b,
                         MomentsDeltaView db, const Cfg& cfg,
                         Workspace& workspace, Stream stream) {
    launch(transposed(a), transposed(as_moments(dz)), as_moments(db),
           BackwardParam{b.var, b.layout}, cfg, workspace, stream,
           "moment_gemm_bwd_par");
}

void moment_gemm_bwd_bias(MomentsDeltaView dz, const float* bias_var,
                          const MomentsDelta& dbias, Stream stream) {
    const int blocks = elementwise_blocks(row_vector(dz.layout.cols));
    bwd_bias_kernel<<<blocks, kElementwiseThreads, 0, stream>>>(dz, bias_var,
                                                                dbias);
    check_cuda(cudaGetLastError(), "moment_gemm_bwd_bias");
}

}  // namespace stealth::kern::cuda
