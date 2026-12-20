#pragma once

#include <cmath>

#include "stealth/kern/elementwise.h"

#ifdef __CUDACC__
#define STEALTH_HOST_DEVICE __host__ __device__
#else
#define STEALTH_HOST_DEVICE
#endif

// The activation formulas, shared by kern::cpu and kern::cuda.
namespace stealth::kern {

struct ActAt {
    float mu;
    float jcb;
};

STEALTH_HOST_DEVICE inline ActAt act_at(Act act, float x) {
    switch (act) {
        case Act::kReLU:
            return x > 0.0f ? ActAt{x, 1.0f} : ActAt{0.0f, 0.0f};
        case Act::kLeakyReLU:
            return x > 0.0f ? ActAt{x, 1.0f}
                            : ActAt{kLeakyReLUSlope * x, kLeakyReLUSlope};
        case Act::kSigmoid: {
            const float s = 1.0f / (1.0f + expf(-x));
            return {s, s * (1.0f - s)};
        }
        case Act::kTanh: {
            const float t = tanhf(x);
            return {t, 1.0f - t * t};
        }
        case Act::kSoftplus:
            // log1pf keeps the precision of small outputs that log(1 + e^x)
            // loses below x = -5.
            return {log1pf(expf(x)), 1.0f / (1.0f + expf(-x))};
    }
    return {0.0f, 0.0f};
}

}  // namespace stealth::kern
