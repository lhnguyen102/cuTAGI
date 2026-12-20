#pragma once

#include <memory>
#include <vector>

#include "stealth/buffer.h"
#include "stealth/layer.h"
#include "stealth/stream.h"
#include "stealth/workspace.h"

namespace stealth {

// A chain of layers: the output of each is the input of the next. The tensors
// passed in are in host memory, the returned ones where the net runs.
class Net {
   public:
    explicit Net(std::vector<std::shared_ptr<Layer>> layers);

    // Moves the parameters. Their deltas restart at zero, and the next call
    // must be forward. A new net runs on the CPU.
    void to(kern::Provider provider);

    // A null var_x means zero variance.
    const MomentsBuffer& forward(const float* mu_x, const float* var_x,
                                 const Shape& shape);

    // The delta of the last output, in the shape of that output.
    void set_delta_z(const float* dmu_z, const float* dvar_z,
                     const Shape& shape);

    // Computes the delta of every parameter, and input_delta() if
    // input_state_update is set.
    void backward();

    const MomentsBuffer& input_delta() const;

    bool input_state_update = false;

   private:
    struct DestroyStream {
        void operator()(Stream stream) const;
    };

    // Throws if another net that shares a layer has moved its parameters.
    void require_params_here() const;
    Ctx ctx();

    std::vector<std::shared_ptr<Layer>> layers_;
    kern::Provider provider_ = kern::Provider::kCpu;
    std::unique_ptr<CUstream_st, DestroyStream> stream_;
    Workspace workspace_;
    // moments_[i] is the input of layer i, the last one the output of the net.
    std::vector<MomentsBuffer> moments_;
    std::vector<MomentsBuffer> deltas_;
    std::vector<Saved> saved_;
    // What the next calls may use: a forward pass, a delta of its output.
    bool has_output_ = false;
    bool has_delta_z_ = false;
    bool has_input_delta_ = false;
};

}  // namespace stealth
