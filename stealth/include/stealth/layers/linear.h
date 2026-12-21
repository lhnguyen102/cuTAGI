#pragma once

#include <optional>
#include <string>
#include <vector>

#include "stealth/layer.h"

namespace stealth {

// z = x W^T + b for x (..., in), W (out, in), b (out).
class Linear : public Layer {
   public:
    // gain_weight and gain_bias scale the initial standard deviation that the
    // variance stands for, not the spread of the initial means.
    Linear(int in_size, int out_size, bool has_bias, float gain_weight,
           float gain_bias, const std::string& init_method);

    std::string repr() const override;
    std::string kernel(const Saved& saved) const override;
    Shape out_shape(const std::vector<Shape>& in) const override;
    void forward(Ctx& ctx, const std::vector<Moments>& in, const Moments& out,
                 Saved& saved) override;
    void backward(Ctx& ctx, const MomentsDelta& dout,
                  const std::vector<MomentsDelta>& din,
                  const Saved& saved) override;
    void param_delta(Ctx& ctx, const MomentsDelta& dout,
                     const Saved& saved) override;
    std::vector<Param*> params() override;

   private:
    int in_size_;
    int out_size_;
    Param weight_;
    std::optional<Param> bias_;
};

}  // namespace stealth
