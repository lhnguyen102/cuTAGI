#include <cute/tensor.hpp>

#include "stealth/cuda_check.h"
#include "stealth/kern/moment_gemm.h"

// All three ops are one contraction over `depth` with independent factors:
//   out.mu  = left.mu right.mu
//   out.var = left.var (right.mu^2 + right.var) + left.mu^2 right.var
// The backward ops are the cases where one factor has no variance. Op::finish
// then adds the bias (forward) or scales by the prior variance (bwd_par).
namespace stealth::kern::cuda {
namespace {

using TileRows = cute::Int<128>;
using TileCols = cute::Int<64>;
using TileDepth = cute::Int<8>;
constexpr int kStages = 2;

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
template <class TileFree>
using TileLayout = decltype(cute::make_layout(
    cute::make_shape(TileFree{}, TileDepth{}, cute::Int<kStages>{}),
    cute::make_stride(cute::_1{}, TileFree{} + cute::_4{},
                      (TileFree{} + cute::_4{}) * TileDepth{})));

template <class TileFree>
struct MomentsTile {
    float mu[cute::cosize_v<TileLayout<TileFree>>];
    float var[cute::cosize_v<TileLayout<TileFree>>];
};

template <class T>
__device__ auto matrix_tensor(T* data, const MatrixLayout& layout) {
    return cute::make_tensor(
        cute::make_gmem_ptr(data), cute::make_shape(layout.rows, layout.cols),
        cute::make_stride(layout.row_stride, layout.col_stride));
}

// One thread's share of loading one factor (free, depth) into shared memory.
template <class TileFree, class WarpLayout, bool kHasVar>
struct FactorLoader {
    MomentsView factor;
    MomentsTile<TileFree>& tile;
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
            make_tensor(make_smem_ptr(smem), TileLayout<TileFree>{});
        Tensor dst = thread_load.partition_D(smem_tiles(_, _, stage));

        // Elements past the matrix edge are zero, so they add nothing.
        Tensor in_bounds = lazy::transform(
            coord, [&](const auto& c) { return elem_less(c, shape); });
        copy_if(tile_load, in_bounds, src, dst);
    }
};

template <class Op>
__global__ __launch_bounds__(kNumThreads) void moment_gemm_kernel(
    MomentsView left, MomentsView right, MomentsView out, Op op) {
    using namespace cute;

    __shared__ MomentsTile<TileRows> left_tile;
    __shared__ MomentsTile<TileCols> right_tile;
    const int row_tile = blockIdx.x;
    const int col_tile = blockIdx.y;
    const FactorLoader<TileRows, typename Op::LeftWarpLayout, Op::kLeftHasVar>
        left_loader{left, left_tile, row_tile};
    const FactorLoader<TileCols, typename Op::RightWarpLayout, Op::kRightHasVar>
        right_loader{right, right_tile, col_tile};

    const Mma mma;
    const auto thread_mma = mma.get_slice(threadIdx.x);
    const auto left_fragment = [&](float* smem) {
        return thread_mma.partition_A(
            make_tensor(make_smem_ptr(smem), TileLayout<TileRows>{}));
    };
    const auto right_fragment = [&](float* smem) {
        return thread_mma.partition_B(
            make_tensor(make_smem_ptr(smem), TileLayout<TileCols>{}));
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
    const auto out_shape = make_shape(out.layout.rows, out.layout.cols);
    Tensor gmem_mu = out_fragment(matrix_tensor(out.mu, out.layout));
    Tensor gmem_var = out_fragment(matrix_tensor(out.var, out.layout));
    Tensor out_coord = out_fragment(make_identity_tensor(out_shape));

    Tensor sum_mu = mma.make_fragment_C(gmem_mu);
    Tensor sum_var = mma.make_fragment_C(gmem_var);
    clear(sum_mu);
    clear(sum_var);

    const int num_depth_tiles = ceil_div(left.layout.cols, TileDepth{});
    const auto load_tile = [&](int depth_index) {
        if (depth_index < num_depth_tiles) {
            left_loader.load(depth_index, depth_index % kStages);
            right_loader.load(depth_index, depth_index % kStages);
        }
        cp_async_fence();
    };
    const auto square = [](float x) { return x * x; };

    for (int i = 0; i < kStages - 1; i++) {
        load_tile(i);
    }
    for (int i = 0; i < num_depth_tiles; i++) {
        // Tile i has landed, and every thread is done with tile i - 1, whose
        // stage the next load overwrites.
        cp_async_wait<kStages - 2>();
        __syncthreads();
        load_tile(i + kStages - 1);

        const int stage = i % kStages;
        CUTE_UNROLL
        for (int k = 0; k < TileDepth{}; k++) {
            Tensor left_mu = make_fragment_like(smem_left_mu(_, _, k, stage));
            Tensor right_mu = make_fragment_like(smem_right_mu(_, _, k, stage));
            copy(smem_left_mu(_, _, k, stage), left_mu);
            copy(smem_right_mu(_, _, k, stage), right_mu);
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
                gemm(mma, left_mu_squared, right_var, sum_var);
            }
            if constexpr (Op::kLeftHasVar) {
                Tensor left_var = make_fragment_like(left_mu);
                copy(smem_left_var(_, _, k, stage), left_var);
                gemm(mma, left_var, right_second_moment, sum_var);
            }
        }
    }

    CUTE_UNROLL
    for (int i = 0; i < size(sum_mu); i++) {
        const auto coord = out_coord(i);
        if (elem_less(coord, out_shape)) {
            op.finish(get<0>(coord), get<1>(coord), sum_mu(i), sum_var(i));
            gmem_mu(i) = sum_mu(i);
            gmem_var(i) = sum_var(i);
        }
    }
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
};

struct BackwardInput {
    static constexpr bool kLeftHasVar = true;
    static constexpr bool kRightHasVar = false;
    using LeftWarpLayout = DepthContiguous;
    using RightWarpLayout = FreeContiguous;

    __device__ void finish(int, int, float&, float&) const {}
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
};

// left: (rows, depth), right: (cols, depth), out: (rows, cols).
template <class Op>
void launch(MomentsView left, MomentsView right, MomentsView out, Op op,
            const char* caller) {
    const dim3 grid(cute::ceil_div(out.layout.rows, TileRows{}),
                    cute::ceil_div(out.layout.cols, TileCols{}));
    moment_gemm_kernel<<<grid, kNumThreads>>>(left, right, out, op);
    check_cuda(cudaGetLastError(), caller);
}

MomentsView transposed(const MomentsView& x) {
    const MatrixLayout& layout = x.layout;
    return {x.mu,
            x.var,
            {layout.cols, layout.rows, layout.col_stride, layout.row_stride}};
}

MomentsView as_moments(const MomentsDeltaView& x) {
    return {x.dmu, x.dvar, x.layout};
}

}  // namespace

void moment_gemm_fwd(MomentsView a, MomentsView b, MomentsView z, GemmEpi epi) {
    launch(a, transposed(b), z, Forward{epi}, "moment_gemm_fwd");
}

void moment_gemm_bwd_in(MomentsDeltaView dz, MomentsView b,
                        MomentsDeltaView da) {
    launch(as_moments(dz), b, as_moments(da), BackwardInput{},
           "moment_gemm_bwd_in");
}

void moment_gemm_bwd_par(MomentsView a, MomentsDeltaView dz, MomentsView b,
                         MomentsDeltaView db) {
    launch(transposed(a), transposed(as_moments(dz)), as_moments(db),
           BackwardParam{b.var, b.layout}, "moment_gemm_bwd_par");
}

}  // namespace stealth::kern::cuda
