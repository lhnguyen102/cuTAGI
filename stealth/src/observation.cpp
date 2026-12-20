#include "stealth/observation.h"

#include <stdexcept>
#include <string>
#include <utility>

#include "kern/observation_math.h"
#include "stealth/kern/provider.h"

namespace stealth {
namespace {

void require_shape(const HostTensor& x, const Shape& shape, const char* name) {
    if (!(x.shape == shape)) {
        throw std::invalid_argument(std::string("observe: ") + name +
                                    " does not have the shape of the output");
    }
}

Buffer copy_to_provider(const Ctx& ctx, const HostTensor& x) {
    Buffer buffer(ctx.provider, x.values.size());
    copy_from_host(ctx.provider, buffer.data(), x.values.data(),
                   x.values.size());
    return buffer;
}

// Labels are floats: every class id up to 2^24 is exact.
constexpr int kMaxHrcClasses = 1 << kern::kMaxHrcLevels;

kern::HrcTree hrc_tree(int num_classes) {
    if (num_classes < 2 || num_classes > kMaxHrcClasses) {
        throw std::invalid_argument("Hrc: num_classes must be in [2, 2^24]");
    }
    kern::HrcTree tree{num_classes, 0, 0, {}};
    while ((1 << tree.num_levels) < num_classes) {
        tree.num_levels++;
    }
    // width[l] = number of units at level l; the leaves are the classes.
    int width[kern::kMaxHrcLevels + 1];
    width[tree.num_levels] = num_classes;
    for (int level = tree.num_levels - 1; level >= 0; level--) {
        width[level] = (width[level + 1] + 1) / 2;
    }
    tree.first_unit[0] = 1;
    for (int level = 1; level < tree.num_levels; level++) {
        tree.first_unit[level] = tree.first_unit[level - 1] + width[level - 1];
    }
    tree.num_units =
        kern::hrc_unit_at(tree, num_classes - 1, tree.num_levels - 1);
    return tree;
}

void require_class_ids(const HostTensor& labels, int num_classes) {
    for (const float label : labels.values) {
        if (!(label >= 0.0f && label < num_classes) ||
            label != static_cast<float>(static_cast<int>(label))) {
            throw std::invalid_argument(
                "Hrc: a label is not a class id in [0, num_classes)");
        }
    }
}

Shape hrc_shape(Shape shape, int dim) {
    if (shape.rank == 4) {
        throw std::invalid_argument("Hrc: labels have more than 3 dimensions");
    }
    shape.dims[shape.rank++] = dim;
    return shape;
}

}  // namespace

Gaussian::Gaussian(HostTensor y, HostTensor var_obs)
    : y_(std::move(y)), var_obs_(std::move(var_obs)) {}

void Gaussian::delta(Ctx& ctx, const Moments& out,
                     const MomentsDelta& dout) const {
    require_shape(y_, out.shape, "y");
    require_shape(var_obs_, out.shape, "var_obs");
    const Buffer y = copy_to_provider(ctx, y_);
    const Buffer var_obs = copy_to_provider(ctx, var_obs_);
    kern::observe_gaussian(ctx.provider, out, y.data(), var_obs.data(), dout,
                           ctx.stream);
}

Heteroscedastic::Heteroscedastic(HostTensor y) : y_(std::move(y)) {}

void Heteroscedastic::delta(Ctx& ctx, const Moments& out,
                            const MomentsDelta& dout) const {
    Shape pairs = out.shape;
    int& last = pairs.dims[pairs.rank - 1];
    if (last % 2 != 0) {
        throw std::invalid_argument(
            "observe: heteroscedastic needs an even last dimension of the "
            "output, (mean, noise variance) pairs");
    }
    last /= 2;
    if (!(y_.shape == pairs)) {
        throw std::invalid_argument(
            "observe: y does not have the shape of the output with its last "
            "dimension halved");
    }
    const Buffer y = copy_to_provider(ctx, y_);
    kern::observe_heteroscedastic(ctx.provider, out, y.data(), dout,
                                  ctx.stream);
}

FromGrad::FromGrad(HostTensor grad, HostTensor fisher)
    : grad_(std::move(grad)), fisher_(std::move(fisher)) {
    for (const float f : fisher_.values) {
        if (f < 0.0f) {
            throw std::invalid_argument("FromGrad: fisher is negative");
        }
    }
}

void FromGrad::delta(Ctx& ctx, const Moments& out,
                     const MomentsDelta& dout) const {
    require_shape(grad_, out.shape, "grad");
    require_shape(fisher_, out.shape, "fisher");
    const Buffer grad = copy_to_provider(ctx, grad_);
    const Buffer fisher = copy_to_provider(ctx, fisher_);
    kern::observe_from_grad(ctx.provider, out, grad.data(), fisher.data(), dout,
                            ctx.stream);
}

Hrc::Hrc(int num_classes, HostTensor labels, HostTensor var_obs)
    : tree_(hrc_tree(num_classes)),
      labels_(std::move(labels)),
      var_obs_(std::move(var_obs)) {
    require_class_ids(labels_, num_classes);
    require_shape(var_obs_, hrc_shape(labels_.shape, tree_.num_levels),
                  "var_obs");
}

void Hrc::delta(Ctx& ctx, const Moments& out, const MomentsDelta& dout) const {
    if (!(out.shape == hrc_shape(labels_.shape, tree_.num_units))) {
        throw std::invalid_argument(
            "observe: hrc needs an output of shape labels.shape + "
            "(num_units,)");
    }
    const Buffer labels = copy_to_provider(ctx, labels_);
    const Buffer var_obs = copy_to_provider(ctx, var_obs_);
    kern::observe_hrc(ctx.provider, out, tree_, labels.data(), var_obs.data(),
                      dout, ctx.stream);
}

int hrc_num_levels(int num_classes) { return hrc_tree(num_classes).num_levels; }

std::vector<int> hrc_path_units(int num_classes, const HostTensor& labels) {
    const kern::HrcTree tree = hrc_tree(num_classes);
    require_class_ids(labels, num_classes);
    std::vector<int> units;
    units.reserve(labels.values.size() * tree.num_levels);
    for (const float label : labels.values) {
        for (int level = 0; level < tree.num_levels; level++) {
            units.push_back(
                kern::hrc_unit_at(tree, static_cast<int>(label), level));
        }
    }
    return units;
}

}  // namespace stealth
