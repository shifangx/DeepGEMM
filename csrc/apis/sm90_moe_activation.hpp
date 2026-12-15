#pragma once

#include <cmath>
#include <optional>
#include <string>
#include <utility>

#include "../utils/exception.hpp"

namespace deep_gemm::mega {

// The activation changes FC1 arithmetic only. Both paths use the same workspace.
inline void check_sm90_activation(const std::string& name) {
    DG_HOST_ASSERT(name == "swiglu" or name == "situ");
}

inline std::pair<float, float> get_sm90_situ_betas(
    const std::string& name, const std::optional<float>& clamp,
    const std::optional<float>& beta, const std::optional<float>& linear_beta) {
    check_sm90_activation(name);
    if (name == "swiglu") {
        DG_HOST_ASSERT(not beta and not linear_beta);
        return {0.f, 0.f};  // Compile out SiTU.
    }
    DG_HOST_ASSERT(not clamp);
    DG_HOST_ASSERT(beta and std::isfinite(*beta) and *beta > 0.f);
    DG_HOST_ASSERT(linear_beta and std::isfinite(*linear_beta) and *linear_beta > 0.f);
    return {*beta, *linear_beta};
}

} // namespace deep_gemm::mega
