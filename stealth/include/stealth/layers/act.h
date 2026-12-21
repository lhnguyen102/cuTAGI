#pragma once

#include <string>
#include <vector>

#include "stealth/kern/elementwise.h"
#include "stealth/kern/reduce.h"
#include "stealth/layer.h"

namespace stealth {

// An activation of each element alone (kern/elementwise.h). Keeps its jcb from
// forward to backward.
class ElementwiseAct : public Layer {
   public:
    explicit ElementwiseAct(kern::Act act) : act_(act) {}

    std::string repr() const override;
    std::string kernel(const Saved&) const override { return "act_fwd"; }
    Shape out_shape(const std::vector<Shape>& in) const override;
    void forward(Ctx& ctx, const std::vector<Moments>& in, const Moments& out,
                 Saved& saved) override;
    void backward(Ctx& ctx, const MomentsDelta& dout,
                  const std::vector<MomentsDelta>& din,
                  const Saved& saved) override;
    bool saves_input() const override { return false; }

   private:
    kern::Act act_;
};

// An activation of each row (kern/reduce.h). Keeps rho and its output from
// forward to backward.
class RowwiseAct : public Layer {
   public:
    explicit RowwiseAct(kern::RowAct act) : act_(act) {}

    std::string repr() const override;
    std::string kernel(const Saved&) const override { return "row_act_fwd"; }
    Shape out_shape(const std::vector<Shape>& in) const override;
    void forward(Ctx& ctx, const std::vector<Moments>& in, const Moments& out,
                 Saved& saved) override;
    void backward(Ctx& ctx, const MomentsDelta& dout,
                  const std::vector<MomentsDelta>& din,
                  const Saved& saved) override;
    bool saves_input() const override { return false; }
    bool saves_output() const override { return true; }

   private:
    kern::RowAct act_;
};

}  // namespace stealth
