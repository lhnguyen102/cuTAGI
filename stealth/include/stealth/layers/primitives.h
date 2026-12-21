#pragma once

#include <cstddef>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "stealth/layer.h"

// Layers whose output moments follow exactly from their inputs: affine maps
// with constant coefficients and changes of layout (design 5.4). None keeps
// anything for backward.
namespace stealth {

class Primitive : public Layer {
   public:
    bool saves_input() const override { return false; }
};

// in[0] + in[1], of the same shape: the means add and the variances add.
class Add : public Primitive {
   public:
    std::string repr() const override { return "Add"; }
    std::string kernel(const Saved&) const override { return "add"; }
    Shape out_shape(const std::vector<Shape>& in) const override;
    void forward(Ctx& ctx, const std::vector<Moments>& in, const Moments& out,
                 Saved& saved) override;
    void backward(Ctx& ctx, const MomentsDelta& dout,
                  const std::vector<MomentsDelta>& din,
                  const Saved& saved) override;
};

// c in: mu c, var c^2.
class MulConst : public Primitive {
   public:
    explicit MulConst(float c) : c_(c) {}

    std::string repr() const override;
    std::string kernel(const Saved&) const override { return "mul_const"; }
    Shape out_shape(const std::vector<Shape>& in) const override;
    void forward(Ctx& ctx, const std::vector<Moments>& in, const Moments& out,
                 Saved& saved) override;
    void backward(Ctx& ctx, const MomentsDelta& dout,
                  const std::vector<MomentsDelta>& din,
                  const Saved& saved) override;

   private:
    float c_;
};

// The input in another shape of the same size, its elements in the same
// row-major order.
class Reshape : public Primitive {
   public:
    explicit Reshape(const Shape& shape) : shape_(shape) {}

    std::string repr() const override;
    std::string kernel(const Saved&) const override { return "copy"; }
    Shape out_shape(const std::vector<Shape>& in) const override;
    void forward(Ctx& ctx, const std::vector<Moments>& in, const Moments& out,
                 Saved& saved) override;
    void backward(Ctx& ctx, const MomentsDelta& dout,
                  const std::vector<MomentsDelta>& din,
                  const Saved& saved) override;
    std::optional<size_t> view_offset(
        const std::vector<Shape>& in) const override;

   private:
    Shape shape_;
};

// Dimension d of the output is dimension dims[d] of the input.
class Permute : public Primitive {
   public:
    explicit Permute(std::vector<int> dims) : dims_(std::move(dims)) {}

    std::string repr() const override;
    std::string kernel(const Saved&) const override { return "copy"; }
    Shape out_shape(const std::vector<Shape>& in) const override;
    void forward(Ctx& ctx, const std::vector<Moments>& in, const Moments& out,
                 Saved& saved) override;
    void backward(Ctx& ctx, const MomentsDelta& dout,
                  const std::vector<MomentsDelta>& din,
                  const Saved& saved) override;

   private:
    std::vector<int> dims_;
};

// Entries start to start + size - 1 of dimension dim.
class Slice : public Primitive {
   public:
    Slice(int dim, int start, int size)
        : dim_(dim), start_(start), size_(size) {}

    std::string repr() const override;
    std::string kernel(const Saved&) const override { return "copy"; }
    Shape out_shape(const std::vector<Shape>& in) const override;
    void forward(Ctx& ctx, const std::vector<Moments>& in, const Moments& out,
                 Saved& saved) override;
    void backward(Ctx& ctx, const MomentsDelta& dout,
                  const std::vector<MomentsDelta>& din,
                  const Saved& saved) override;
    // Only where the dimensions before dim are all 1.
    std::optional<size_t> view_offset(
        const std::vector<Shape>& in) const override;

   private:
    int dim_;
    int start_;
    int size_;
};

// The inputs one after another along dimension dim.
class Cat : public Primitive {
   public:
    explicit Cat(int dim) : dim_(dim) {}

    std::string repr() const override;
    std::string kernel(const Saved&) const override { return "copy"; }
    Shape out_shape(const std::vector<Shape>& in) const override;
    void forward(Ctx& ctx, const std::vector<Moments>& in, const Moments& out,
                 Saved& saved) override;
    void backward(Ctx& ctx, const MomentsDelta& dout,
                  const std::vector<MomentsDelta>& din,
                  const Saved& saved) override;

   private:
    int dim_;
};

}  // namespace stealth
