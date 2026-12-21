#pragma once

#include <algorithm>
#include <cstddef>

namespace stealth {

struct Shape {
    int rank;
    int dims[4];

    size_t size() const {
        size_t n = 1;
        for (int i = 0; i < rank; i++) {
            n *= dims[i];
        }
        return n;
    }
};

inline bool operator==(const Shape& a, const Shape& b) {
    return a.rank == b.rank && std::equal(a.dims, a.dims + a.rank, b.dims);
}

struct Moments {
    float* mu;
    float* var;
    float* cov = nullptr;  // reserved: edges carry the diagonal only
    Shape shape;

    static size_t bytes(const Shape& shape) {
        return 2 * shape.size() * sizeof(float);
    }
};

struct MomentsDelta {
    float* dmu;
    float* dvar;
    Shape shape;
};

// For kernels that treat both alike: copies, sums.
inline Moments as_moments(const MomentsDelta& delta) {
    return {delta.dmu, delta.dvar, nullptr, delta.shape};
}

}  // namespace stealth
