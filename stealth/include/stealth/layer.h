#pragma once

#include <cstddef>
#include <optional>
#include <string>
#include <vector>

#include "stealth/buffer.h"
#include "stealth/kern/moment_gemm.h"
#include "stealth/kern/provider.h"
#include "stealth/moments.h"
#include "stealth/stream.h"
#include "stealth/tune/tuner.h"
#include "stealth/workspace.h"

namespace stealth {

// Where and with what a layer runs its kernels.
struct Ctx {
    kern::Provider provider;
    Stream stream;
    Workspace& workspace;
    tune::Tuner& tuner;
};

// What backward and param_delta read from the forward pass. The caller keeps
// input and output unchanged until then.
struct Saved {
    Moments input;
    Moments output;
    // One float per input element: the jcb of an elementwise act, rho of a
    // row act (kern/reduce.h).
    Buffer jcb;
    // Of the MomentGemm that forward ran, for Layer::kernel. None on the CPU.
    std::optional<kern::Cfg> fwd_cfg;
};

// A learnable tensor with its PyTorch name and shape.
struct Param {
    std::string name;
    MomentsBuffer value;
    MomentsBuffer delta;  // of the last backward pass
};

// One node of a network: a list of inputs, one output.
class Layer {
   public:
    virtual ~Layer() = default;

    // "<kind>" or "<kind>(<sizes>)", for Net::graph: "ReLU",
    // "Linear(784, 100)". A node without a path is named by its kind.
    virtual std::string repr() const = 0;

    // The kern:: function that forward ran, for Net::graph.
    virtual std::string kernel(const Saved& saved) const = 0;

    // Throws std::invalid_argument if the layer does not accept `in`.
    virtual Shape out_shape(const std::vector<Shape>& in) const = 0;

    virtual void forward(Ctx& ctx, const std::vector<Moments>& in,
                         const Moments& out, Saved& saved) = 0;

    // Applies the Jacobian of this layer only. Overwrites din, one per input.
    virtual void backward(Ctx& ctx, const MomentsDelta& dout,
                          const std::vector<MomentsDelta>& din,
                          const Saved& saved) = 0;

    // Overwrites the delta of every parameter.
    virtual void param_delta(Ctx&, const MomentsDelta& /*dout*/, const Saved&) {
    }

    virtual std::vector<Param*> params() { return {}; }

    // Whether Saved points to the input or the output edges. A plan keeps
    // those edges unchanged until this layer has run backward.
    virtual bool saves_input() const { return true; }
    virtual bool saves_output() const { return false; }

    // If the output is the elements of in[0] from this one on, in the same
    // order, a plan places the output there and does not run forward.
    virtual std::optional<size_t> view_offset(
        const std::vector<Shape>& /*in*/) const {
        return std::nullopt;
    }
};

}  // namespace stealth
