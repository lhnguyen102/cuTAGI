#include "stealth/buffer.h"

#include <algorithm>
#include <vector>

#include "stealth/cuda_check.h"

namespace stealth {
namespace {

void fill_zero(kern::Provider provider, float* data, size_t num_floats) {
    if (provider == kern::Provider::kCuda) {
        check_cuda(cudaMemset(data, 0, num_floats * sizeof(float)),
                   "fill_zero");
    } else {
        std::fill_n(data, num_floats, 0.0f);
    }
}

float* allocate(kern::Provider provider, size_t num_floats) {
    if (provider == kern::Provider::kCpu) {
        return new float[num_floats];
    }
    float* data = nullptr;
    check_cuda(cudaMalloc(&data, num_floats * sizeof(float)), "Buffer");
    return data;
}

}  // namespace

Buffer::Buffer(kern::Provider provider, size_t num_floats)
    : data_(allocate(provider, num_floats), FreeFloats{provider}),
      num_floats_(num_floats) {
    fill_zero(provider, data(), num_floats);
}

void Buffer::reserve(kern::Provider provider, size_t num_floats) {
    if (provider != this->provider() || num_floats > num_floats_) {
        *this = Buffer();
        *this = Buffer(provider, num_floats);
    }
}

void FreeFloats::operator()(float* data) const {
    if (provider == kern::Provider::kCuda) {
        cudaFree(data);
    } else {
        delete[] data;
    }
}

void copy_from_host(kern::Provider provider, float* dst, const float* host,
                    size_t num_floats) {
    if (provider == kern::Provider::kCuda) {
        check_cuda(cudaMemcpy(dst, host, num_floats * sizeof(float),
                              cudaMemcpyHostToDevice),
                   "copy_from_host");
    } else {
        std::copy_n(host, num_floats, dst);
    }
}

void copy_to_host(kern::Provider provider, float* host, const float* src,
                  size_t num_floats) {
    if (provider == kern::Provider::kCuda) {
        check_cuda(cudaMemcpy(host, src, num_floats * sizeof(float),
                              cudaMemcpyDeviceToHost),
                   "copy_to_host");
    } else {
        std::copy_n(src, num_floats, host);
    }
}

MomentsBuffer::MomentsBuffer(kern::Provider provider, const Shape& shape) {
    reserve(provider, shape);
}

void MomentsBuffer::reserve(kern::Provider provider, const Shape& shape) {
    data_.reserve(provider, Moments::bytes(shape) / sizeof(float));
    shape_ = shape;
}

Moments MomentsBuffer::as_moments() const {
    return {data_.data(), data_.data() + shape_.size(), nullptr, shape_};
}

MomentsDelta MomentsBuffer::as_delta() const {
    const Moments x = as_moments();
    return {x.mu, x.var, x.shape};
}

void copy_from_host(kern::Provider provider, const Moments& dst,
                    const float* host_mu, const float* host_var) {
    const size_t size = dst.shape.size();
    copy_from_host(provider, dst.mu, host_mu, size);
    if (host_var != nullptr) {
        copy_from_host(provider, dst.var, host_var, size);
    } else {
        fill_zero(provider, dst.var, size);
    }
}

void copy_to_host(kern::Provider provider, float* host_mu, float* host_var,
                  const Moments& src) {
    copy_to_host(provider, host_mu, src.mu, src.shape.size());
    copy_to_host(provider, host_var, src.var, src.shape.size());
}

void MomentsBuffer::copy_from_host(const float* host_mu,
                                   const float* host_var) {
    stealth::copy_from_host(provider(), as_moments(), host_mu, host_var);
}

void MomentsBuffer::copy_to_host(float* host_mu, float* host_var) const {
    stealth::copy_to_host(provider(), host_mu, host_var, as_moments());
}

MomentsBuffer MomentsBuffer::copy_to(kern::Provider provider) const {
    std::vector<float> mu(shape_.size());
    std::vector<float> var(shape_.size());
    copy_to_host(mu.data(), var.data());
    MomentsBuffer copy(provider, shape_);
    copy.copy_from_host(mu.data(), var.data());
    return copy;
}

}  // namespace stealth
