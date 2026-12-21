#pragma once

#include <cstddef>
#include <memory>
#include <vector>

#include "stealth/kern/provider.h"
#include "stealth/moments.h"

namespace stealth {

struct FreeFloats {
    kern::Provider provider = kern::Provider::kCpu;
    void operator()(float* data) const;
};

// A row-major tensor in host memory.
struct HostTensor {
    Shape shape;
    std::vector<float> values;
};

// Floats in the memory that the kernels of `provider` use. They start as zero.
class Buffer {
   public:
    Buffer() = default;
    Buffer(kern::Provider provider, size_t num_floats);

    // Makes room for num_floats. The contents are undefined afterwards.
    void reserve(kern::Provider provider, size_t num_floats);

    float* data() const { return data_.get(); }
    size_t num_floats() const { return num_floats_; }
    kern::Provider provider() const { return data_.get_deleter().provider; }

   private:
    std::unique_ptr<float, FreeFloats> data_;
    size_t num_floats_ = 0;
};

// Copies between host memory and the memory of `provider`. On CUDA a copy waits
// for the kernels launched before it, and later kernels wait for the copy, also
// on a stream made with cudaStreamCreate.
void copy_from_host(kern::Provider provider, float* dst, const float* host,
                    size_t num_floats);
void copy_to_host(kern::Provider provider, float* host, const float* src,
                  size_t num_floats);
// A null host_var means zero variance.
void copy_from_host(kern::Provider provider, const Moments& dst,
                    const float* host_mu, const float* host_var);
void copy_to_host(kern::Provider provider, float* host_mu, float* host_var,
                  const Moments& src);

// Owns the two arrays of a Moments or of a MomentsDelta.
class MomentsBuffer {
   public:
    MomentsBuffer() = default;
    MomentsBuffer(kern::Provider provider, const Shape& shape);

    // Makes room for `shape`. The contents are undefined afterwards.
    void reserve(kern::Provider provider, const Shape& shape);

    const Shape& shape() const { return shape_; }
    kern::Provider provider() const { return data_.provider(); }
    Moments as_moments() const;
    MomentsDelta as_delta() const;

    // A null host_var means zero variance.
    void copy_from_host(const float* host_mu, const float* host_var);
    void copy_to_host(float* host_mu, float* host_var) const;
    MomentsBuffer copy_to(kern::Provider provider) const;

   private:
    Buffer data_;
    Shape shape_{};
};

}  // namespace stealth
