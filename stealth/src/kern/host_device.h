#pragma once

#ifdef __CUDACC__
#define STEALTH_HOST_DEVICE __host__ __device__
#else
#define STEALTH_HOST_DEVICE
#endif
