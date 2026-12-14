#include <pybind11/pybind11.h>

#include "stealth/cute_smoke.h"
#include "stealth/version.h"

PYBIND11_MODULE(cutagi_stealth, m) {
    m.def("version", [] { return stealth::kVersion; });
    m.def("_cute_smoke", &stealth::cute_smoke);
}
