#include "stealth/layers/primitives.h"

#include <algorithm>
#include <sstream>
#include <stdexcept>
#include <string>

#include "stealth/kern/provider.h"

namespace stealth {
namespace {

struct Strides {
    size_t at[4];
};

Strides row_major_strides(const Shape& shape) {
    const kern::CopyLayout dense = kern::dense_copy_layout(shape);
    Strides strides{};
    std::copy(dense.src_strides, dense.src_strides + shape.rank, strides.at);
    return strides;
}

kern::CopyLayout copy_layout(const Shape& dims, const Strides& src,
                             const Strides& dst) {
    kern::CopyLayout layout{dims.rank, {}, {}, {}};
    for (int d = 0; d < dims.rank; d++) {
        layout.dims[d] = dims.dims[d];
        layout.src_strides[d] = src.at[d];
        layout.dst_strides[d] = dst.at[d];
    }
    return layout;
}

Moments offset_by(const Moments& x, size_t elements) {
    return {x.mu + elements, x.var + elements, nullptr, x.shape};
}

void copy_all(Ctx& ctx, const Moments& src, const Moments& dst) {
    kern::copy(ctx.provider, src, dst, kern::dense_copy_layout(src.shape),
               ctx.stream);
}

void require(bool ok, const std::string& what) {
    if (!ok) {
        throw std::invalid_argument(what);
    }
}

const Shape& one_input(const std::vector<Shape>& in, const char* layer) {
    require(in.size() == 1, std::string(layer) + " takes one input");
    return in[0];
}

void require_dim(int dim, const Shape& shape, const char* layer) {
    require(dim >= 0 && dim < shape.rank,
            std::string(layer) + ": no dimension " + std::to_string(dim));
}

// "2, 3, 5"
std::string joined(const int* values, int count) {
    std::string text;
    for (int i = 0; i < count; i++) {
        text += (i == 0 ? "" : ", ") + std::to_string(values[i]);
    }
    return text;
}

}  // namespace

std::string MulConst::repr() const {
    std::ostringstream text;
    text << "MulConst(" << c_ << ")";
    return text.str();
}

std::string Reshape::repr() const {
    return "Reshape(" + joined(shape_.dims, shape_.rank) + ")";
}

std::string Permute::repr() const {
    return "Permute(" + joined(dims_.data(), static_cast<int>(dims_.size())) +
           ")";
}

std::string Slice::repr() const {
    return "Slice(dim=" + std::to_string(dim_) + ", " + std::to_string(start_) +
           ":" + std::to_string(start_ + size_) + ")";
}

std::string Cat::repr() const {
    return "Cat(dim=" + std::to_string(dim_) + ")";
}

Shape Add::out_shape(const std::vector<Shape>& in) const {
    require(in.size() == 2 && in[0] == in[1],
            "Add takes two inputs of the same shape");
    return in[0];
}

void Add::forward(Ctx& ctx, const std::vector<Moments>& in, const Moments& out,
                  Saved&) {
    kern::add(ctx.provider, in[0], in[1], out, ctx.stream);
}

void Add::backward(Ctx& ctx, const MomentsDelta& dout,
                   const std::vector<MomentsDelta>& din, const Saved&) {
    for (const MomentsDelta& delta : din) {
        copy_all(ctx, as_moments(dout), as_moments(delta));
    }
}

Shape MulConst::out_shape(const std::vector<Shape>& in) const {
    return one_input(in, "MulConst");
}

void MulConst::forward(Ctx& ctx, const std::vector<Moments>& in,
                       const Moments& out, Saved&) {
    kern::mul_const(ctx.provider, in[0], c_, out, ctx.stream);
}

void MulConst::backward(Ctx& ctx, const MomentsDelta& dout,
                        const std::vector<MomentsDelta>& din, const Saved&) {
    kern::mul_const(ctx.provider, as_moments(dout), c_, as_moments(din[0]),
                    ctx.stream);
}

Shape Reshape::out_shape(const std::vector<Shape>& in) const {
    require(one_input(in, "Reshape").size() == shape_.size(),
            "Reshape: the input and the shape differ in size");
    return shape_;
}

void Reshape::forward(Ctx& ctx, const std::vector<Moments>& in,
                      const Moments& out, Saved&) {
    copy_all(ctx, in[0], out);
}

void Reshape::backward(Ctx& ctx, const MomentsDelta& dout,
                       const std::vector<MomentsDelta>& din, const Saved&) {
    copy_all(ctx, as_moments(dout), as_moments(din[0]));
}

std::optional<size_t> Reshape::view_offset(const std::vector<Shape>&) const {
    return 0;
}

Shape Permute::out_shape(const std::vector<Shape>& in) const {
    const Shape& shape = one_input(in, "Permute");
    std::vector<int> sorted = dims_;
    std::sort(sorted.begin(), sorted.end());
    bool is_permutation = static_cast<int>(dims_.size()) == shape.rank;
    for (int d = 0; is_permutation && d < shape.rank; d++) {
        is_permutation = sorted[d] == d;
    }
    require(is_permutation,
            "Permute: dims must order every dimension of the input once");
    Shape out{shape.rank, {}};
    for (int d = 0; d < shape.rank; d++) {
        out.dims[d] = shape.dims[dims_[d]];
    }
    return out;
}

namespace {

// The strides of the input, taken in the order of the output's dimensions.
Strides permuted_strides(const Shape& in, const std::vector<int>& dims) {
    const Strides strides = row_major_strides(in);
    Strides permuted{};
    for (size_t d = 0; d < dims.size(); d++) {
        permuted.at[d] = strides.at[dims[d]];
    }
    return permuted;
}

}  // namespace

void Permute::forward(Ctx& ctx, const std::vector<Moments>& in,
                      const Moments& out, Saved&) {
    const kern::CopyLayout layout =
        copy_layout(out.shape, permuted_strides(in[0].shape, dims_),
                    row_major_strides(out.shape));
    kern::copy(ctx.provider, in[0], out, layout, ctx.stream);
}

void Permute::backward(Ctx& ctx, const MomentsDelta& dout,
                       const std::vector<MomentsDelta>& din, const Saved&) {
    const kern::CopyLayout layout =
        copy_layout(dout.shape, row_major_strides(dout.shape),
                    permuted_strides(din[0].shape, dims_));
    kern::copy(ctx.provider, as_moments(dout), as_moments(din[0]), layout,
               ctx.stream);
}

Shape Slice::out_shape(const std::vector<Shape>& in) const {
    Shape out = one_input(in, "Slice");
    require_dim(dim_, out, "Slice");
    require(start_ >= 0 && size_ >= 1 && start_ + size_ <= out.dims[dim_],
            "Slice: entries " + std::to_string(start_) + " to " +
                std::to_string(start_ + size_ - 1) + " are not all in " +
                "dimension " + std::to_string(dim_));
    out.dims[dim_] = size_;
    return out;
}

void Slice::forward(Ctx& ctx, const std::vector<Moments>& in,
                    const Moments& out, Saved&) {
    const Strides strides = row_major_strides(in[0].shape);
    const kern::CopyLayout layout =
        copy_layout(out.shape, strides, row_major_strides(out.shape));
    kern::copy(ctx.provider, offset_by(in[0], start_ * strides.at[dim_]), out,
               layout, ctx.stream);
}

void Slice::backward(Ctx& ctx, const MomentsDelta& dout,
                     const std::vector<MomentsDelta>& din, const Saved&) {
    const Moments whole = as_moments(din[0]);
    kern::zero(ctx.provider, whole, ctx.stream);
    const Strides strides = row_major_strides(din[0].shape);
    const kern::CopyLayout layout =
        copy_layout(dout.shape, row_major_strides(dout.shape), strides);
    kern::copy(ctx.provider, as_moments(dout),
               offset_by(whole, start_ * strides.at[dim_]), layout, ctx.stream);
}

std::optional<size_t> Slice::view_offset(const std::vector<Shape>& in) const {
    const Shape& shape = in[0];
    for (int d = 0; d < dim_; d++) {
        if (shape.dims[d] != 1) {
            return std::nullopt;
        }
    }
    return start_ * row_major_strides(shape).at[dim_];
}

Shape Cat::out_shape(const std::vector<Shape>& in) const {
    require(!in.empty(), "Cat takes one input or more");
    require_dim(dim_, in[0], "Cat");
    const auto without_dim = [&](Shape shape) {
        shape.dims[dim_] = 0;
        return shape;
    };
    Shape out = in[0];
    out.dims[dim_] = 0;
    for (const Shape& shape : in) {
        require(without_dim(shape) == without_dim(in[0]),
                "Cat: the inputs differ in a dimension other than " +
                    std::to_string(dim_));
        out.dims[dim_] += shape.dims[dim_];
    }
    return out;
}

void Cat::forward(Ctx& ctx, const std::vector<Moments>& in, const Moments& out,
                  Saved&) {
    const Strides out_strides = row_major_strides(out.shape);
    size_t start = 0;
    for (const Moments& part : in) {
        const kern::CopyLayout layout =
            copy_layout(part.shape, row_major_strides(part.shape), out_strides);
        kern::copy(ctx.provider, part,
                   offset_by(out, start * out_strides.at[dim_]), layout,
                   ctx.stream);
        start += part.shape.dims[dim_];
    }
}

void Cat::backward(Ctx& ctx, const MomentsDelta& dout,
                   const std::vector<MomentsDelta>& din, const Saved&) {
    const Strides out_strides = row_major_strides(dout.shape);
    size_t start = 0;
    for (const MomentsDelta& part : din) {
        const kern::CopyLayout layout =
            copy_layout(part.shape, out_strides, row_major_strides(part.shape));
        kern::copy(ctx.provider,
                   offset_by(as_moments(dout), start * out_strides.at[dim_]),
                   as_moments(part), layout, ctx.stream);
        start += part.shape.dims[dim_];
    }
}

}  // namespace stealth
