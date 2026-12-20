#pragma once

#include <vector>

#include "stealth/buffer.h"
#include "stealth/kern/observation.h"
#include "stealth/layer.h"

namespace stealth {

// What was observed of a net's output and how: writes the delta of the
// output, the Kalman gain times the innovation (design 5.7). The act of the
// output applies its own jcb in backward. An element whose delta is not
// finite, or whose observation is NaN, gets 0.
class ObservationModel {
   public:
    virtual ~ObservationModel() = default;

    // Throws std::invalid_argument if the observation does not fit out.
    virtual void delta(Ctx& ctx, const Moments& out,
                       const MomentsDelta& dout) const = 0;
};

// y ~ N(out, var_obs), both in the shape of out:
//   dmu = (y - mu) / (var + var_obs), dvar = -1 / (var + var_obs)
class Gaussian : public ObservationModel {
   public:
    Gaussian(HostTensor y, HostTensor var_obs);

    void delta(Ctx& ctx, const Moments& out,
               const MomentsDelta& dout) const override;

   private:
    HostTensor y_;
    HostTensor var_obs_;
};

// out holds (mean, noise variance) pairs along its last dimension, y one
// float per pair: y ~ N(mean, noise variance), and the noise variance is
// learned too (AGVI, as legacy update_heteros). The noise variance is the
// output of EvenExp, so positive. An infinite y gives 0 too, as legacy.
class Heteroscedastic : public ObservationModel {
   public:
    explicit Heteroscedastic(HostTensor y);

    void delta(Ctx& ctx, const Moments& out,
               const MomentsDelta& dout) const override;

   private:
    HostTensor y_;
};

// grad = d log p(y | out) / d mu and fisher, its Fisher information, in the
// shape of out:
//   dmu = grad / (1 + fisher var), dvar = -fisher / (1 + fisher var)
// gaussian(var_obs) is grad = (y - mu) / var_obs, fisher = 1 / var_obs.
class FromGrad : public ObservationModel {
   public:
    // Throws std::invalid_argument if a fisher is negative.
    FromGrad(HostTensor grad, HostTensor fisher);

    void delta(Ctx& ctx, const Moments& out,
               const MomentsDelta& dout) const override;

   private:
    HostTensor grad_;
    HostTensor fisher_;
};

// Hierarchical softmax over num_classes (kern::HrcTree): each label is observed
// at +1 or -1 on the units of its path, y ~ N(out, var_obs) there, as Gaussian;
// every other unit gets 0.
class Hrc : public ObservationModel {
   public:
    // labels: one class id in [0, num_classes) per token, as floats.
    // var_obs: labels.shape + (num_levels,). Throws std::invalid_argument if
    // num_classes is not in [2, 2^24], a label is not a class id or var_obs
    // has another shape.
    Hrc(int num_classes, HostTensor labels, HostTensor var_obs);

    // out: labels.shape + (num_units,).
    void delta(Ctx& ctx, const Moments& out,
               const MomentsDelta& dout) const override;

   private:
    kern::HrcTree tree_;
    HostTensor labels_;
    HostTensor var_obs_;
};

// ceil(log2 num_classes). Throws as Hrc.
int hrc_num_levels(int num_classes);

// The 1-based unit ids of each label's path, labels.shape + (num_levels,)
// in row-major order. Throws as Hrc.
std::vector<int> hrc_path_units(int num_classes, const HostTensor& labels);

}  // namespace stealth
