#pragma once

#include <cstddef>

namespace stealth {

// One device buffer for temporaries of kernels that run one after another on a
// stream. Each kernel overwrites what the previous one left.
class Workspace {
   public:
    Workspace() = default;
    ~Workspace();
    Workspace(const Workspace&) = delete;
    Workspace& operator=(const Workspace&) = delete;

    // Returns room for num_floats; a later call may invalidate the pointer.
    float* reserve(size_t num_floats);

   private:
    float* data_ = nullptr;
    size_t capacity_ = 0;
};

}  // namespace stealth
