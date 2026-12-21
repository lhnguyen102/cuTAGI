#include <pybind11/pybind11.h>

#include "stealth/cute_smoke.h"
#include "stealth/param_init.h"
#include "stealth/version.h"

namespace stealth {
void bind_kern(pybind11::module_& m);
void bind_net(pybind11::module_& m);
void bind_linear(pybind11::module_& m);
void bind_act(pybind11::module_& m);
void bind_observation(pybind11::module_& m);
void bind_primitives(pybind11::module_& m);
}  // namespace stealth

PYBIND11_MODULE(cutagi_stealth, m) {
    m.def("version", [] { return stealth::kVersion; });
    m.def("_cute_smoke", &stealth::cute_smoke);
    m.def("manual_seed", &stealth::manual_seed);
    stealth::bind_kern(m);
    stealth::bind_net(m);
    stealth::bind_linear(m);
    stealth::bind_act(m);
    stealth::bind_observation(m);
    stealth::bind_primitives(m);
}
