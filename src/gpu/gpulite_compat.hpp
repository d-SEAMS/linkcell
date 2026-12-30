#pragma once

#if defined(_WIN32) && !defined(NOMINMAX)
#define NOMINMAX
#endif

#include <cassert>
#include <optional>

#include <gpulite/gpulite.hpp>

namespace linkcell {
namespace gpu {

/// The error of a call that needs a device while available() is false.
inline constexpr char kNoDevice[] =
    "no CUDA device, or the CUDA driver or nvrtc is not loaded";

} // namespace gpu
} // namespace linkcell
