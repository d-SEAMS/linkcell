#include "linkcell_gpu.h"
#include "linkcell_gpu.hpp"

#if defined(LINKCELL_HAS_GPULITE)
#include "gpulite_compat.hpp"
#endif

#include <cstddef>
#include <exception>
#include <new>
#include <string>

namespace {

thread_local std::string g_err;

void set_err(const char *msg) { g_err = msg ? msg : ""; }

void set_exc() {
  try {
    throw;
  } catch (const std::exception &e) {
    set_err(e.what());
  } catch (...) {
    set_err("unknown exception");
  }
}

bool counts_fit(size_t n, size_t k, size_t n_frames) {
  constexpr size_t lim = 2147483647u;
  if (n > lim || k > lim || n_frames > lim) {
    return false;
  }
  if (n != 0 && n_frames > lim / n) {
    return false;
  }
  const size_t frames = n * n_frames;
  if (k != 0 && frames > lim / k) {
    return false;
  }
  return true;
}

} // namespace

extern "C" {

int lc_gpu_available(void) {
#if defined(LINKCELL_HAS_GPULITE)
  return linkcell::gpu::available() ? 1 : 0;
#else
  return 0;
#endif
}

const char *lc_gpu_last_error(void) {
  return g_err.empty() ? nullptr : g_err.c_str();
}

struct lc_gpu_workspace {
#if defined(LINKCELL_HAS_GPULITE)
  linkcell::gpu::Workspace ws;
#endif
};

lc_gpu_workspace *lc_gpu_workspace_new(void) {
#if defined(LINKCELL_HAS_GPULITE)
  if (!linkcell::gpu::available()) {
    set_err("CUDA driver or nvrtc not loaded");
    return nullptr;
  }
  try {
    return new lc_gpu_workspace();
  } catch (...) {
    set_exc();
    return nullptr;
  }
#else
  set_err("built without gpulite");
  return nullptr;
#endif
}

void lc_gpu_workspace_free(lc_gpu_workspace *ws) { delete ws; }

#if defined(LINKCELL_HAS_GPULITE)
static linkcell::Cell cell_from_c(const lc_cell *simbox) {
  return linkcell::Cell(*simbox);
}
#endif

int lc_gpu_knearest(lc_gpu_workspace *ws, const double *xyz, size_t n,
                    const struct lc_cell *simbox, size_t k, const int *mask,
                    double cell_hint, int *out_nn, double *out_d2) {
  return lc_gpu_knearest_many(ws, xyz, n, 1, simbox, k, mask, cell_hint,
                              out_nn, out_d2, 1);
}

int lc_gpu_knearest_many(lc_gpu_workspace *ws, const double *xyz, size_t n,
                         size_t n_frames, const struct lc_cell *simbox,
                         size_t k, const int *mask, double cell_hint,
                         int *out_nn, double *out_d2, int wait) {
#if defined(LINKCELL_HAS_GPULITE)
  if (ws == nullptr || xyz == nullptr || simbox == nullptr ||
      out_nn == nullptr) {
    set_err("null pointer");
    return 1;
  }
  if (!counts_fit(n, k, n_frames)) {
    set_err("size overflow");
    return 1;
  }
  try {
    auto cell = cell_from_c(simbox);
    const size_t out_len = n * k * n_frames;
    ws->ws.knearest_into_many(xyz, n, n_frames, cell, k, out_nn, out_len, mask,
                              cell_hint, wait != 0, nullptr, out_d2);
    set_err(nullptr);
    return 0;
  } catch (...) {
    set_exc();
    return 1;
  }
#else
  (void)ws;
  (void)xyz;
  (void)n;
  (void)n_frames;
  (void)simbox;
  (void)k;
  (void)mask;
  (void)cell_hint;
  (void)out_nn;
  (void)out_d2;
  (void)wait;
  set_err("built without gpulite");
  return 1;
#endif
}

int lc_gpu_knearest_many_dcell(lc_gpu_workspace *ws, const double *xyz,
                               size_t n, size_t n_frames, const double *cell,
                               int cell_n, size_t k, const int *mask,
                               double cell_hint, int *out_nn, double *out_d2,
                               int wait) {
#if defined(LINKCELL_HAS_GPULITE)
  if (ws == nullptr || xyz == nullptr || cell == nullptr ||
      out_nn == nullptr) {
    set_err("null pointer");
    return 1;
  }
  if (!counts_fit(n, k, n_frames)) {
    set_err("size overflow");
    return 1;
  }
  try {
    const size_t out_len = n * k * n_frames;
    ws->ws.knearest_into_many_dcell(xyz, n, n_frames, cell, cell_n, k, out_nn,
                                    out_len, mask, cell_hint, wait != 0,
                                    out_d2);
    set_err(nullptr);
    return 0;
  } catch (...) {
    set_exc();
    return 1;
  }
#else
  (void)ws;
  (void)xyz;
  (void)n;
  (void)n_frames;
  (void)cell;
  (void)cell_n;
  (void)k;
  (void)mask;
  (void)cell_hint;
  (void)out_nn;
  (void)out_d2;
  (void)wait;
  set_err("built without gpulite");
  return 1;
#endif
}

void *lc_gpu_queue(lc_gpu_workspace *ws) {
#if defined(LINKCELL_HAS_GPULITE)
  if (ws == nullptr) {
    return nullptr;
  }
  try {
    return ws->ws.queue();
  } catch (...) {
    set_exc();
    return nullptr;
  }
#else
  (void)ws;
  return nullptr;
#endif
}

void lc_gpu_wait(lc_gpu_workspace *ws) {
#if defined(LINKCELL_HAS_GPULITE)
  if (ws == nullptr) {
    return;
  }
  try {
    ws->ws.wait();
  } catch (...) {
    set_exc();
  }
#else
  (void)ws;
#endif
}

int lc_gpu_alloc(void **ptr, size_t bytes) {
#if defined(LINKCELL_HAS_GPULITE)
  if (ptr == nullptr) {
    set_err("null pointer");
    return 1;
  }
  if (!linkcell::gpu::available()) {
    set_err("CUDA driver or nvrtc not loaded");
    return 1;
  }
  try {
    auto &rt = gpulite::CUDART::instance();
    auto st = rt.cudaMalloc(ptr, bytes);
    if (st != cudaSuccess) {
      set_err(rt.cudaGetErrorString(st));
      return 1;
    }
    set_err(nullptr);
    return 0;
  } catch (...) {
    set_exc();
    return 1;
  }
#else
  (void)ptr;
  (void)bytes;
  set_err("built without gpulite");
  return 1;
#endif
}

void lc_gpu_free(void *ptr) {
#if defined(LINKCELL_HAS_GPULITE)
  if (ptr != nullptr && gpulite::CUDART::loaded()) {
    try {
      gpulite::CUDART::instance().cudaFree(ptr);
    } catch (...) {
      set_exc();
    }
  }
#else
  (void)ptr;
#endif
}

int lc_gpu_memcpy(void *dst, const void *src, size_t bytes, int kind) {
#if defined(LINKCELL_HAS_GPULITE)
  if (bytes == 0) {
    set_err(nullptr);
    return 0;
  }
  if (dst == nullptr || src == nullptr) {
    set_err("null pointer");
    return 1;
  }
  if (!linkcell::gpu::available()) {
    set_err("CUDA driver or nvrtc not loaded");
    return 1;
  }
  try {
    auto &rt = gpulite::CUDART::instance();
    auto st = rt.cudaMemcpy(dst, src, bytes, static_cast<cudaMemcpyKind>(kind));
    if (st != cudaSuccess) {
      set_err(rt.cudaGetErrorString(st));
      return 1;
    }
    set_err(nullptr);
    return 0;
  } catch (...) {
    set_exc();
    return 1;
  }
#else
  (void)dst;
  (void)src;
  (void)bytes;
  (void)kind;
  set_err("built without gpulite");
  return 1;
#endif
}

int lc_gpu_fill_i32(void *ptr, int value, size_t n) {
#if defined(LINKCELL_HAS_GPULITE)
  if (ptr == nullptr && n != 0) {
    set_err("null pointer");
    return 1;
  }
  if (!linkcell::gpu::available()) {
    set_err("CUDA driver or nvrtc not loaded");
    return 1;
  }
  if (n > SIZE_MAX / sizeof(int)) {
    set_err("size overflow");
    return 1;
  }
  try {
    auto &rt = gpulite::CUDART::instance();
    if (value == 0 || value == -1) {
      const unsigned char byte = value == 0 ? 0 : 0xFF;
      auto st = rt.cudaMemset(ptr, byte, n * sizeof(int));
      if (st != cudaSuccess) {
        set_err(rt.cudaGetErrorString(st));
        return 1;
      }
      set_err(nullptr);
      return 0;
    }
    set_err("lc_gpu_fill_i32 only supports 0 and -1");
    return 1;
  } catch (...) {
    set_exc();
    return 1;
  }
#else
  (void)ptr;
  (void)value;
  (void)n;
  set_err("built without gpulite");
  return 1;
#endif
}

} // extern "C"
