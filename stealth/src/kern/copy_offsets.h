#pragma once

#include <cstddef>

#include "host_device.h"
#include "stealth/kern/elementwise.h"

namespace stealth::kern {

struct CopyOffsets {
    size_t src;
    size_t dst;
};

// The offsets of the i-th index of the layout, the last dimension fastest.
STEALTH_HOST_DEVICE inline CopyOffsets copy_offsets(const CopyLayout& layout,
                                                    size_t i) {
    CopyOffsets at{0, 0};
    for (int d = layout.rank - 1; d >= 0; d--) {
        const size_t index = i % layout.dims[d];
        i /= layout.dims[d];
        at.src += index * layout.src_strides[d];
        at.dst += index * layout.dst_strides[d];
    }
    return at;
}

}  // namespace stealth::kern
