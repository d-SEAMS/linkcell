#ifndef LINKCELL_HPP
#define LINKCELL_HPP

#if defined(_MSC_VER)
#if !defined(_MSVC_LANG) || _MSVC_LANG < 201703L
#error "linkcell.hpp requires C++17 or later"
#endif
#elif defined(__cplusplus) && __cplusplus < 201703L
#error "linkcell.hpp requires C++17 or later"
#endif

extern "C" {
#include "linkcell.h"
}

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace linkcell {

// The destructor in src/error.cpp is the key function and lives in the
// shared library linkcell_eh, so every image sees one typeinfo. Windows
// exports it from that library and imports it everywhere else.
// LINKCELL_EH_STATIC is the fully static link: one copy in each final image.
#if defined(LINKCELL_EH_STATIC)
#define LINKCELL_EH_API
#elif defined(_WIN32)
#if defined(LINKCELL_EH_BUILDING)
#define LINKCELL_EH_API __declspec(dllexport)
#else
#define LINKCELL_EH_API __declspec(dllimport)
#endif
#elif defined(__GNUC__) || defined(__clang__)
#define LINKCELL_EH_API __attribute__((visibility("default")))
#else
#define LINKCELL_EH_API
#endif

/// Failure from a neighbour search. `status()` is the C ABI return: for
/// the row grid an `LC_STATUS_*` code, never `LC_STATUS_OK` or
/// `LC_STATUS_STOPPED`; for the other calls the nonzero they returned.
/// libc++ matches a `catch` by the typeinfo address. This class has one
/// address because its destructor is the key function.
#if defined(_MSC_VER)
#pragma warning(push)
#pragma warning(disable : 4275) // std::runtime_error has no dll interface
#endif
class LINKCELL_EH_API Error : public std::runtime_error {
public:
  Error(int status, std::string message);
  explicit Error(std::string message);
  Error(const Error &);
  Error(Error &&) noexcept;
  Error &operator=(const Error &);
  Error &operator=(Error &&) noexcept;
  ~Error() override;

  [[nodiscard]] int status() const noexcept;

private:
  int status_;
};
#if defined(_MSC_VER)
#pragma warning(pop)
#endif
#undef LINKCELL_EH_API

/// Periodic parallelepiped. Fields match `lc_cell` (lattice vectors
/// a, b, c and dump-cell origin).
struct Cell {
  std::array<double, 3> a{};
  std::array<double, 3> b{};
  std::array<double, 3> c{};
  std::array<double, 3> origin{};

  Cell() = default;

  explicit Cell(const lc_cell &raw) noexcept
      : a{raw.ax, raw.ay, raw.az}, b{raw.bx, raw.by, raw.bz},
        c{raw.cx, raw.cy, raw.cz}, origin{raw.ox, raw.oy, raw.oz} {}

  static Cell ortho(double lx, double ly, double lz) noexcept {
    Cell cell;
    cell.a = {lx, 0.0, 0.0};
    cell.b = {0.0, ly, 0.0};
    cell.c = {0.0, 0.0, lz};
    return cell;
  }

  static Cell from_vectors(std::array<double, 3> a, std::array<double, 3> b,
                           std::array<double, 3> c,
                           std::array<double, 3> origin = {}) noexcept {
    Cell cell;
    cell.a = a;
    cell.b = b;
    cell.c = c;
    cell.origin = origin;
    return cell;
  }

  [[nodiscard]] lc_cell raw() const noexcept {
    return lc_cell{a[0],        a[1],        a[2],        b[0],
                   b[1],        b[2],        c[0],        c[1],
                   c[2],        origin[0],   origin[1],   origin[2]};
  }

  [[nodiscard]] explicit operator lc_cell() const noexcept { return raw(); }
};

/// Owned packed n-by-k neighbour indices.
///
/// `data()[i * k() + j]` is the j-th neighbour of source i, nearest
/// first. The slot is -1 when that neighbour is missing (masked or
/// isolated). The constructor throws when `n * k` overflows or a
/// buffer is not that length. `neighbour` and `dist2` throw
/// `std::out_of_range` when `i` or `j` is outside the row.
class Neighbours {
public:
  Neighbours() = default;

  Neighbours(std::vector<int> idx, std::size_t n, std::size_t k)
      : Neighbours(std::move(idx),
                   std::vector<double>(
                       (k != 0 && n > std::numeric_limits<std::size_t>::max() / k)
                           ? 0
                           : n * k,
                       std::numeric_limits<double>::quiet_NaN()),
                   n, k) {}

  Neighbours(std::vector<int> idx, std::vector<double> d2, std::size_t n,
             std::size_t k)
      : idx_(std::move(idx)), d2_(std::move(d2)), n_(n), k_(k) {
    if (k != 0 && n > std::numeric_limits<std::size_t>::max() / k) {
      throw Error("n * k overflows");
    }
    if (idx_.size() != n * k || d2_.size() != n * k) {
      throw Error("out buffer length must be n * k");
    }
  }

  /// j-th neighbour of source i, or -1 if missing.
  [[nodiscard]] int neighbour(std::size_t i, std::size_t j) const {
    if (i >= n_ || j >= k_) {
      throw std::out_of_range("linkcell: neighbour index out of range");
    }
    return idx_[i * k_ + j];
  }

  /// Squared distance of neighbour (i, j). Unused slots are NaN.
  /// Throws `std::out_of_range` when `i >= n()` or `j >= k()`.
  [[nodiscard]] double dist2(std::size_t i, std::size_t j) const {
    if (i >= n_ || j >= k_) {
      throw std::out_of_range("linkcell: neighbour index out of range");
    }
    return d2_[i * k_ + j];
  }

  [[nodiscard]] std::size_t n() const noexcept { return n_; }
  [[nodiscard]] std::size_t k() const noexcept { return k_; }
  [[nodiscard]] std::size_t size() const noexcept { return n_ * k_; }
  [[nodiscard]] const int *data() const noexcept { return idx_.data(); }
  [[nodiscard]] const double *distances() const noexcept { return d2_.data(); }
  [[nodiscard]] const int *begin() const noexcept { return idx_.data(); }
  [[nodiscard]] const int *end() const noexcept { return idx_.data() + size(); }

private:
  std::vector<int> idx_;
  std::vector<double> d2_;
  std::size_t n_ = 0;
  std::size_t k_ = 0;
};

namespace detail {

template <typename R, typename Xyz, typename Count, typename... Rest>
Count count_arg(R (*)(Xyz, Count, Rest...));

// C ABI counts are size_t. Convert through the declared parameter
// type and refuse truncation if a future header regresses.
using lc_count = decltype(count_arg(&lc_knearest));

static_assert(std::is_integral<lc_count>::value,
              "lc_knearest count parameter must be an integral type");

inline lc_count to_c_count(std::size_t v, const char *what) {
  const auto maxv =
      static_cast<std::size_t>(std::numeric_limits<lc_count>::max());
  if (v > maxv) {
    throw Error(std::string("linkcell: ") + what +
                " exceeds the C ABI count range");
  }
  return static_cast<lc_count>(v);
}

inline void call_c(const double *xyz, std::size_t n, const Cell &cell,
                   std::size_t k, int *out, const int *mask, double cell_hint,
                   double *out_d2 = nullptr, std::size_t n_frames = 1) {
  if (n == 0 || n_frames == 0) {
    throw Error("no points");
  }
  if (k == 0) {
    throw Error("k must be at least 1");
  }
  if (xyz == nullptr || out == nullptr) {
    throw Error("null pointer");
  }
  const lc_cell raw = cell.raw();
  const int status = lc_knearest_many(
      xyz, to_c_count(n, "n"), to_c_count(n_frames, "n_frames"), &raw,
      to_c_count(k, "k"), mask, cell_hint, out, out_d2);
  if (status != 0) {
    const char *msg = lc_last_error();
    throw Error(status, msg ? std::string(msg)
                            : std::string("linkcell: knearest failed"));
  }
}

} // namespace detail

/// Write packed indices into caller-owned `out` of length `out_len`.
/// `out_len` must be `n * k`. `mask` is nullptr or n ints.
inline void knearest_into(const double *xyz, std::size_t n, const Cell &cell,
                          std::size_t k, int *out, std::size_t out_len,
                          const int *mask = nullptr, double cell_hint = 0.0,
                          double *out_d2 = nullptr) {
  if (k != 0 && n > std::numeric_limits<std::size_t>::max() / k) {
    throw Error("n * k overflows");
  }
  if (out_len != n * k) {
    throw Error("out buffer length must be n * k");
  }
  detail::call_c(xyz, n, cell, k, out, mask, cell_hint, out_d2);
}

/// Frame-major batch. `xyz` is `n_frames * n * 3`. `out` / `out_d2`
/// are `n_frames * n * k`.
inline void knearest_into_many(const double *xyz, std::size_t n,
                               std::size_t n_frames, const Cell &cell,
                               std::size_t k, int *out, std::size_t out_len,
                               const int *mask = nullptr,
                               double cell_hint = 0.0,
                               double *out_d2 = nullptr) {
  if (k != 0 && n_frames != 0 &&
      n > std::numeric_limits<std::size_t>::max() / k / n_frames) {
    throw Error("n * k * n_frames overflows");
  }
  if (out_len != n * k * n_frames) {
    throw Error("out buffer length must be n_frames * n * k");
  }
  detail::call_c(xyz, n, cell, k, out, mask, cell_hint, out_d2, n_frames);
}

/// The k-nearest graph as CSR into `offsets` (n + 1) and `cols`; see
/// `lc_knearest_csr` for the row order. `mask` is nullptr or n ints.
inline void knearest_csr(const double *xyz, std::size_t n, const Cell &cell,
                         std::size_t k, bool mutual, std::vector<int> &offsets,
                         std::vector<int> &cols, const int *mask = nullptr,
                         double cell_hint = 0.0) {
  if (n == 0) {
    throw Error("no points");
  }
  if (k == 0) {
    throw Error("k must be at least 1");
  }
  if (xyz == nullptr) {
    throw Error("null pointer");
  }
  if (n == std::numeric_limits<std::size_t>::max()) {
    throw Error("n + 1 overflows");
  }
  offsets.resize(n + 1);
  struct Sink {
    std::vector<int> *cols;
    int empty_slot;
    static int *grow(void *raw, std::size_t total) noexcept {
      auto *self = static_cast<Sink *>(raw);
      try {
        self->cols->resize(total);
      } catch (...) {
        return nullptr;
      }
      int *data = self->cols->data();
      return data != nullptr ? data : &self->empty_slot;
    }
  } sink{&cols, 0};
  const lc_cell raw = cell.raw();
  const int status =
      lc_knearest_csr(xyz, detail::to_c_count(n, "n"), &raw,
                      detail::to_c_count(k, "k"), mask, cell_hint, mutual ? 1 : 0,
                      offsets.data(), &Sink::grow, &sink);
  if (status != 0) {
    const char *msg = lc_last_error();
    throw Error(status, msg ? std::string(msg)
                            : std::string("linkcell: knearest_csr failed"));
  }
}

/// One allocation of n * k indices. `neighbour(i, j)` is the j-th
/// neighbour of i, or -1.
[[nodiscard]] inline Neighbours
knearest(const double *xyz, std::size_t n, const Cell &cell, std::size_t k,
         const int *mask = nullptr, double cell_hint = 0.0) {
  if (k != 0 && n > std::numeric_limits<std::size_t>::max() / k) {
    throw Error("n * k overflows");
  }
  std::vector<int> out(n * k, -1);
  std::vector<double> d2(n * k, std::numeric_limits<double>::quiet_NaN());
  detail::call_c(xyz, n, cell, k, out.data(), mask, cell_hint, d2.data());
  return Neighbours(std::move(out), std::move(d2), n, k);
}

/// `std::vector<std::array<double, 3>>` is already packed n * 3 doubles.
[[nodiscard]] inline Neighbours
knearest(const std::vector<std::array<double, 3>> &xyz, const Cell &cell,
         std::size_t k, const int *mask = nullptr, double cell_hint = 0.0) {
  const double *ptr = xyz.empty() ? nullptr : xyz.front().data();
  return knearest(ptr, xyz.size(), cell, k, mask, cell_hint);
}

/// One atom-image inside a cutoff. `shift` is vesin / tonari `S`.
/// Displacement is `r_j - r_i + S H` in the caller's basis.
struct ShiftedPair {
  int i = 0;
  int j = 0;
  std::array<int, 3> shift{{0, 0, 0}};
  double dist2 = 0.0;
};

/// Pairs with squared distance strictly below `cutoff * cutoff`.
///
/// `half` keeps one side of `(i, j, S)` and `(j, i, -S)`. This is the
/// cutoff list. k-nearest is [`knearest`].
[[nodiscard]] inline std::vector<ShiftedPair>
pairs_within(const double *xyz, std::size_t n, const Cell &cell, double cutoff,
             const int *mask = nullptr, double cell_hint = 0.0,
             bool half = false) {
  if (n == 0 || xyz == nullptr) {
    throw Error("no points");
  }
  static_assert(sizeof(ShiftedPair) == sizeof(lc_pair) &&
                    alignof(ShiftedPair) == alignof(lc_pair) &&
                    offsetof(ShiftedPair, j) == offsetof(lc_pair, j) &&
                    offsetof(ShiftedPair, shift) == offsetof(lc_pair, shift) &&
                    offsetof(ShiftedPair, dist2) == offsetof(lc_pair, dist2),
                "ShiftedPair must match lc_pair");
  const lc_cell raw = cell.raw();
  std::size_t count = 0;
  // The query keeps its search on this thread; the fill below writes
  // the rows from it.
  const int status = lc_pairs_within_rows(
      xyz, detail::to_c_count(n, "n"), &raw, cutoff, mask, cell_hint,
      half ? 1 : 0, nullptr, 0, &count);
  if (status != 0) {
    const char *msg = lc_last_error();
    throw Error(status, msg ? std::string(msg)
                            : std::string("linkcell: pairs_within failed"));
  }
  if (count == 0) {
    return {};
  }
  std::vector<ShiftedPair> out(count);
  std::size_t wrote = 0;
  const int fill = lc_pairs_within_rows(
      xyz, detail::to_c_count(n, "n"), &raw, cutoff, mask, cell_hint,
      half ? 1 : 0, reinterpret_cast<lc_pair *>(out.data()), count, &wrote);
  if (fill != 0) {
    const char *msg = lc_last_error();
    throw Error(fill, msg ? std::string(msg)
                          : std::string("linkcell: pairs_within failed"));
  }
  if (wrote > count) {
    throw Error("linkcell: pairs_within wrote past its buffer");
  }
  out.resize(wrote);
  return out;
}

/// How many partner stencils have been built in this process.
[[nodiscard]] inline std::uint64_t stencil_builds() noexcept {
  return lc_stencil_builds();
}

/// Cartesian half pair list of an open cluster.
///
/// Each row has `i < j`, shift zero, and squared distance strictly
/// below `cutoff * cutoff`. Bins are the occupied Cartesian cells. Their
/// partner stencil depends on the cutoff and `cell_hint` alone, so it is
/// reused by frames that occupy other bins.
[[nodiscard]] inline std::vector<ShiftedPair>
pairs_open(const double *xyz, std::size_t n, double cutoff,
           double cell_hint = 0.0) {
  if (xyz == nullptr) {
    throw Error("null pointer");
  }
  if (n == 0) {
    return {};
  }
  static_assert(sizeof(ShiftedPair) == sizeof(lc_pair) &&
                    alignof(ShiftedPair) == alignof(lc_pair),
                "ShiftedPair must match lc_pair");
  std::size_t count = 0;
  const int status = lc_pairs_open(xyz, detail::to_c_count(n, "n"), cutoff,
                                   cell_hint, nullptr, 0, &count);
  if (status != 0) {
    const char *msg = lc_last_error();
    throw Error(status, msg ? std::string(msg)
                            : std::string("linkcell: pairs_open failed"));
  }
  if (count == 0) {
    return {};
  }
  std::vector<ShiftedPair> out(count);
  std::size_t wrote = 0;
  const int fill =
      lc_pairs_open(xyz, detail::to_c_count(n, "n"), cutoff, cell_hint,
                    reinterpret_cast<lc_pair *>(out.data()), count, &wrote);
  if (fill != 0) {
    const char *msg = lc_last_error();
    throw Error(fill, msg ? std::string(msg)
                          : std::string("linkcell: pairs_open failed"));
  }
  if (wrote > count) {
    throw Error("linkcell: pairs_open wrote past its buffer");
  }
  out.resize(wrote);
  return out;
}

/// [`pairs_within`] with a periodicity mask.
///
/// `periodic[k]` false is an open axis. `closed` keeps the cutoff
/// boundary, on a periodic cell too. `exclude_self_images` drops
/// `i == j`.
[[nodiscard]] inline std::vector<ShiftedPair>
pairs_within_pbc(const double *xyz, std::size_t n, const Cell &cell,
                 const std::array<bool, 3> &periodic, double cutoff,
                 const int *mask = nullptr, double cell_hint = 0.0,
                 bool half = false, bool closed = false,
                 bool exclude_self_images = false) {
  if (xyz == nullptr) {
    throw Error("null pointer");
  }
  if (n == 0) {
    return {};
  }
  const int pbc[3] = {periodic[0] ? 1 : 0, periodic[1] ? 1 : 0,
                      periodic[2] ? 1 : 0};
  const lc_cell raw = cell.raw();
  std::size_t count = 0;
  const int status = lc_pairs_within_pbc(
      xyz, detail::to_c_count(n, "n"), &raw, pbc, cutoff, mask, cell_hint,
      half ? 1 : 0, closed ? 1 : 0, exclude_self_images ? 1 : 0, nullptr, 0,
      &count);
  if (status != 0) {
    const char *msg = lc_last_error();
    throw Error(status, msg ? std::string(msg)
                            : std::string("linkcell: pairs_within_pbc failed"));
  }
  if (count == 0) {
    return {};
  }
  std::vector<ShiftedPair> out(count);
  std::size_t wrote = 0;
  const int fill = lc_pairs_within_pbc(
      xyz, detail::to_c_count(n, "n"), &raw, pbc, cutoff, mask, cell_hint,
      half ? 1 : 0, closed ? 1 : 0, exclude_self_images ? 1 : 0,
      reinterpret_cast<lc_pair *>(out.data()), count, &wrote);
  if (fill != 0) {
    const char *msg = lc_last_error();
    throw Error(fill, msg ? std::string(msg)
                          : std::string("linkcell: pairs_within_pbc failed"));
  }
  if (wrote > count) {
    throw Error("linkcell: pairs_within_pbc wrote past its buffer");
  }
  out.resize(wrote);
  return out;
}

/// Cutoff neighbours as CSR rows; see `lc_pairs_within_csr`. Row `i` is
/// `cols[offsets[i]] .. cols[offsets[i + 1] - 1]`, ascending, each
/// neighbour once. `dist2` is filled when `with_dist2` is set.
struct PairCsr {
  std::vector<int> offsets;
  std::vector<int> cols;
  std::vector<double> dist2;
};

/// `lc_pairs_within_csr` into `out`, keeping its capacity. One call
/// writes the rows when `out.cols` already has room for them; otherwise
/// a second call copies the rows the first kept.
inline void pairs_within_csr(const double *xyz, std::size_t n,
                             const Cell &cell, double cutoff, PairCsr &out,
                             bool half = false,
                             const std::array<bool, 3> &periodic = {true, true,
                                                                    true},
                             const int *mask = nullptr, double cell_hint = 0.0,
                             bool with_dist2 = false) {
  if (n > 0 && xyz == nullptr) {
    throw Error("null pointer");
  }
  if (n == std::numeric_limits<std::size_t>::max()) {
    throw Error("n + 1 overflows");
  }
  const int pbc[3] = {periodic[0] ? 1 : 0, periodic[1] ? 1 : 0,
                      periodic[2] ? 1 : 0};
  const lc_cell raw = cell.raw();
  out.offsets.resize(n + 1);
  out.cols.resize(out.cols.capacity());
  if (with_dist2) {
    out.dist2.resize(out.cols.size());
  } else {
    out.dist2.clear();
  }
  std::size_t need_offsets = 0;
  std::size_t need_cols = 0;
  // A non-null buffer of zero length still takes part in the fill.
  int spare_col = 0;
  double spare_d2 = 0.0;
  const auto call = [&]() {
    int *cols = out.cols.empty() ? &spare_col : out.cols.data();
    double *d2 = !with_dist2 ? nullptr
                 : out.dist2.empty() ? &spare_d2
                                     : out.dist2.data();
    return lc_pairs_within_csr(xyz, n, &raw, pbc, cutoff, mask, cell_hint,
                               half ? 1 : 0, out.offsets.data(),
                               out.offsets.size(), cols, d2, out.cols.size(),
                               &need_offsets, &need_cols);
  };
  int status = call();
  if (status != 0 && need_offsets == n + 1 && need_cols > out.cols.size()) {
    out.cols.resize(need_cols);
    if (with_dist2) {
      out.dist2.resize(need_cols);
    }
    status = call();
  }
  if (status != 0) {
    const char *msg = lc_last_error();
    throw Error(status, msg ? std::string(msg)
                            : std::string("linkcell: pairs_within_csr failed"));
  }
  out.cols.resize(need_cols);
  if (with_dist2) {
    out.dist2.resize(need_cols);
  }
}

/// The C ABI a header or a library was built for; see `lc_abi`.
struct AbiStamp {
  std::uint16_t major = 0;
  std::uint16_t minor = 0;
  std::uint16_t layout_revision = 0;

  friend bool operator==(const AbiStamp &a, const AbiStamp &b) noexcept {
    return a.major == b.major && a.minor == b.minor &&
           a.layout_revision == b.layout_revision;
  }
  friend bool operator!=(const AbiStamp &a, const AbiStamp &b) noexcept {
    return !(a == b);
  }
};

/// The ABI of the header this translation unit compiled against.
[[nodiscard]] constexpr AbiStamp header_abi() noexcept {
  return AbiStamp{LC_ABI_MAJOR, LC_ABI_MINOR, LC_ABI_LAYOUT_REVISION};
}

/// The ABI of the library in this process; see `lc_abi_stamp`. Throws
/// `Error` when the library does not write one.
[[nodiscard]] inline AbiStamp library_abi() {
  lc_abi raw{};
  raw.size = static_cast<std::uint32_t>(sizeof raw);
  const std::int32_t status = lc_abi_stamp(&raw);
  if (status != LC_STATUS_OK) {
    throw Error(status, "linkcell: the library wrote no ABI stamp");
  }
  return AbiStamp{raw.major, raw.minor, raw.layout_revision};
}

/// True when the library serves this header: the same major and the same
/// layout revision; see `lc_abi_compatible`.
[[nodiscard]] inline bool abi_compatible() noexcept {
  lc_abi host{};
  host.size = static_cast<std::uint32_t>(sizeof host);
  host.major = LC_ABI_MAJOR;
  host.minor = LC_ABI_MINOR;
  host.layout_revision = LC_ABI_LAYOUT_REVISION;
  return lc_abi_compatible(&host) == 1;
}

/// What the library does; see `lc_caps`. A member the library does not
/// know is false.
struct Capabilities {
  bool open_axes = false;
  bool closed_periodic = false;
  bool row_stop = false;
  bool threads = false;
  /// Fields of `NeighborRequest` the request entry knows; 0 without it.
  int request_fields = 0;
};

namespace detail {

/// The row-grid operations of the library in this process, and what it
/// reports it can do.
struct RowLibrary {
  lc_row_ops ops{};
  Capabilities caps{};
};

/// Checks the ABI stamp, takes the operations table, and reads the
/// capabilities, once. Throws `Error` when the library does not serve
/// this header or lacks an operation the wrapper cannot do without.
inline const RowLibrary &row_library() {
  static const RowLibrary library = [] {
    if (!abi_compatible()) {
      throw Error(LC_STATUS_UNSUPPORTED,
                  "linkcell: the library does not serve the ABI of this "
                  "header");
    }
    RowLibrary found;
    found.ops.size = static_cast<std::uint32_t>(sizeof found.ops);
    const std::int32_t got = lc_row_ops_get(&found.ops);
    if (got != LC_STATUS_OK) {
      throw Error(got, "linkcell: the library gave no row-grid operations");
    }
    const lc_row_ops &ops = found.ops;
    if (ops.build == nullptr || ops.update == nullptr || ops.free == nullptr ||
        ops.info == nullptr || ops.bound == nullptr || ops.rows == nullptr ||
        ops.point == nullptr || ops.cursor == nullptr || ops.fill == nullptr ||
        ops.last_error == nullptr || ops.capabilities == nullptr) {
      throw Error(LC_STATUS_UNSUPPORTED,
                  "linkcell: the library lacks a row-grid operation this "
                  "header needs");
    }
    lc_caps raw{};
    raw.size = static_cast<std::uint32_t>(sizeof raw);
    const std::int32_t read = ops.capabilities(&raw);
    if (read != LC_STATUS_OK) {
      throw Error(read, "linkcell: the library reported no capabilities");
    }
    found.caps.open_axes = raw.open_axes != 0;
    found.caps.closed_periodic = raw.closed_periodic != 0;
    found.caps.row_stop = raw.row_stop != 0;
    found.caps.threads = raw.threads != 0;
    found.caps.request_fields = raw.request_fields;
    return found;
  }();
  return library;
}

} // namespace detail

/// The capabilities of the library in this process.
[[nodiscard]] inline Capabilities capabilities() {
  return detail::row_library().caps;
}

/// One entry of a row: an image of point `j` within the radius of point
/// `i`. `vector` is `r_j - r_i` with `shift` applied, and `dist2` the
/// squared distance the radius test compared.
struct Row {
  std::size_t i = 0;
  std::size_t j = 0;
  std::array<int, 3> shift{};
  std::array<double, 3> vector{};
  double dist2 = 0.0;
};

/// Where a buffered read of rows stands; made by `RowGrid::cursor`. It
/// belongs to the bins it was made for: after `RowGrid::update` it is
/// stale, and `fill_rows` throws.
struct RowCursor {
  std::size_t point = 0;
  std::size_t entry = 0;
  std::uint64_t epoch = 0;
  bool half = false;
};

/// What a row grid is built for; see `lc_row_build`.
struct RowQuery {
  double cutoff = 0.0;
  /// Added to the cutoff: the rows are tested against `cutoff + skin`.
  double skin = 0.0;
  std::array<bool, 3> periodic{true, true, true};
  /// Bin edge. Zero or less leaves it to the library.
  double cell_hint = 0.0;
  /// Keep a pair exactly at the radius.
  bool closed = false;
  /// Drop the periodic images of a point itself.
  bool exclude_self_images = false;
};

/// What a grid was bound to; see `lc_row_info`.
struct RowInfo {
  std::size_t points = 0;
  std::size_t bins = 0;
  std::uint64_t epoch = 0;
  double radius = 0.0;
  std::array<bool, 3> periodic{};
  bool closed = false;
  bool exclude_self_images = false;
};

/// The bins of one cutoff search, kept so its rows can be read without a
/// stored pair list; see `lc_row_ops`.
///
/// Every call goes through the operations table of the library, after
/// its ABI stamp and capabilities were checked. A query the library
/// reports it cannot serve throws `Error` with `LC_STATUS_UNSUPPORTED`;
/// it never gives a different list.
///
/// The grid owns its handle and releases it when destroyed. It moves and
/// does not copy, and every member of a moved-from grid but the
/// destructor and assignment throws. The grid keeps no pointer of the
/// caller: positions, cell, and mask may go away once a constructor or
/// `update` returns.
///
/// The const members read the grid and change no row of it, so several
/// threads may call them on one grid at once, each `fill_rows` with its
/// own cursor. `update`, move, and destruction need the grid to
/// themselves: no other thread may be in any member, and a visitor must
/// not call them on the grid it is visiting.
class RowGrid {
public:
  /// Bin `n` points, `xyz` being `n` packed `x y z` triples. `mask` is
  /// nullptr or `n` flags, nonzero to keep the point. Throws `Error`
  /// with the library's message; `status()` is the `LC_STATUS_*` code,
  /// which tells a geometry the library cannot bin
  /// (`LC_STATUS_TOO_MANY_CELLS`, `LC_STATUS_OVERFLOW`) from a bad one.
  RowGrid(const double *xyz, std::size_t n, const Cell &cell,
          const RowQuery &query, const std::int32_t *mask = nullptr)
      : lib_(&detail::row_library()) {
    const lc_cell raw = cell.raw();
    const lc_row_build args = build_args(xyz, n, raw, query, mask);
    lc_row_grid *built = nullptr;
    const std::int32_t status = lib_->ops.build(&args, &built);
    if (status != LC_STATUS_OK) {
      // Copy the message before free. free is another library call and
      // can replace the text fail() would read.
      const char *msg = lib_->ops.last_error();
      std::string saved = msg != nullptr
                              ? std::string(msg)
                              : std::string("linkcell: row grid build failed");
      lib_->ops.free(built);
      throw Error(status, saved);
    }
    if (built == nullptr) {
      throw Error(LC_STATUS_NULL, "linkcell: the library returned no row grid");
    }
    grid_ = built;
  }

  /// The same for points held as triples.
  RowGrid(const std::vector<std::array<double, 3>> &xyz, const Cell &cell,
          const RowQuery &query, const std::int32_t *mask = nullptr)
      : RowGrid(xyz.empty() ? nullptr : xyz.front().data(), xyz.size(), cell,
                query, mask) {}

  /// Bin `n` points for a serialized `NeighborRequest`; see
  /// `build_request` of `lc_row_ops`. `mask` is nullptr or `n` flags.
  /// `half`, if not nullptr, receives the shell the request declares,
  /// for the caller to pass to each read. Throws `Error` with
  /// `LC_STATUS_UNSUPPORTED` when the library has no request support.
  [[nodiscard]] static RowGrid from_request(const double *xyz, std::size_t n,
                                            const std::uint8_t *request,
                                            std::size_t request_len,
                                            const std::int32_t *mask = nullptr,
                                            bool *half = nullptr) {
    RowGrid grid;
    grid.lib_ = &detail::row_library();
    if (grid.lib_->ops.build_request == nullptr) {
      throw Error(LC_STATUS_UNSUPPORTED,
                  "linkcell: the library was built without NeighborRequest "
                  "support");
    }
    lc_row_request args{};
    args.size = static_cast<std::uint32_t>(sizeof args);
    args.xyz = xyz;
    args.n = n;
    args.mask = mask;
    args.request = request;
    args.request_len = request_len;
    std::int32_t declared_half = 0;
    const std::int32_t status =
        grid.lib_->ops.build_request(&args, &declared_half, &grid.grid_);
    if (status != LC_STATUS_OK) {
      grid.fail(status, "row grid build from a request failed");
    }
    if (grid.grid_ == nullptr) {
      throw Error(LC_STATUS_NULL, "linkcell: the library returned no row grid");
    }
    if (half != nullptr) {
      *half = declared_half != 0;
    }
    return grid;
  }

  ~RowGrid() { release(); }

  RowGrid(const RowGrid &) = delete;
  RowGrid &operator=(const RowGrid &) = delete;

  RowGrid(RowGrid &&other) noexcept
      : lib_(other.lib_), grid_(std::exchange(other.grid_, nullptr)) {}

  RowGrid &operator=(RowGrid &&other) noexcept {
    if (this != &other) {
      release();
      lib_ = other.lib_;
      grid_ = std::exchange(other.grid_, nullptr);
    }
    return *this;
  }

  /// Bin new points, a new cell, or a new query, and make every cursor
  /// of this grid stale. After a throw the grid is unchanged: it holds
  /// the bins it held before, and its cursors still read them.
  void update(const double *xyz, std::size_t n, const Cell &cell,
              const RowQuery &query, const std::int32_t *mask = nullptr) {
    lc_row_grid *grid = handle();
    const lc_cell raw = cell.raw();
    const lc_row_build args = build_args(xyz, n, raw, query, mask);
    check(lib_->ops.update(grid, &args), "row grid update failed");
  }

  /// The same for points held as triples.
  void update(const std::vector<std::array<double, 3>> &xyz, const Cell &cell,
              const RowQuery &query, const std::int32_t *mask = nullptr) {
    update(xyz.empty() ? nullptr : xyz.front().data(), xyz.size(), cell, query,
           mask);
  }

  /// What the grid is bound to.
  [[nodiscard]] RowInfo info() const {
    lc_row_info raw{};
    raw.size = static_cast<std::uint32_t>(sizeof raw);
    check(lib_->ops.info(handle(), &raw), "row grid info failed");
    RowInfo out;
    out.points = static_cast<std::size_t>(raw.points);
    out.bins = static_cast<std::size_t>(raw.bins);
    out.epoch = raw.epoch;
    out.radius = raw.radius;
    out.periodic = {raw.periodic[0] != 0, raw.periodic[1] != 0,
                    raw.periodic[2] != 0};
    out.closed = raw.boundary == LC_BOUNDARY_CLOSED;
    out.exclude_self_images = raw.exclude_self_images != 0;
    return out;
  }

  /// Number of points, masked ones included. Rows are `0 .. size()`.
  [[nodiscard]] std::size_t size() const { return info().points; }

  /// Number of bins the grid holds.
  [[nodiscard]] std::size_t bins() const { return info().bins; }

  /// An upper bound on the entries of every full row together, from the
  /// bin occupancy alone; see `bound` of `lc_row_ops`. A caller that
  /// must decide whether a stored list fits in memory reads this.
  [[nodiscard]] std::uint64_t candidate_bound() const {
    std::uint64_t bound = 0;
    check(lib_->ops.bound(handle(), &bound), "row grid bound failed");
    return bound;
  }

  /// Visit the rows of points `begin .. end` in ascending point order.
  ///
  /// `visit` takes a `const Row &` and returns void, or a bool that is
  /// false to stop the walk; any other return type does not compile.
  /// The `Row` lives for that one call, so a visitor copies what it
  /// keeps. Entries of one row come in bin order, not sorted by `j`;
  /// that order does not depend on how a range is split. `half` keeps
  /// the entries the half list has under `i`. Returns true when every
  /// entry was visited and false when `visit` stopped the walk. An
  /// exception thrown by `visit` stops the walk and is rethrown here.
  /// Throws `Error` for `begin > end` and for a range past `size()`.
  template <typename F>
  bool for_rows(std::size_t begin, std::size_t end, bool half,
                F &&visit) const {
    lc_row_grid *grid = handle();
    need_stop<F>();
    Visit<F> state{visit, nullptr};
    return finish(lib_->ops.rows(grid, begin, end, half ? 1 : 0,
                                 &RowGrid::trampoline<F>, &state),
                  state.thrown);
  }

  /// `for_rows` with each row in ascending order of `j`, and the images
  /// of one `j` in ascending order of their shift, compared axis by axis.
  /// That order does not depend on the bins. Throws `Error` with
  /// `LC_STATUS_UNSUPPORTED` when the loaded library is older than this
  /// call.
  template <typename F>
  bool for_rows_by_index(std::size_t begin, std::size_t end, bool half,
                         F &&visit) const {
    lc_row_grid *grid = handle();
    need_stop<F>();
    if (lib_->ops.rows_by_index == nullptr) {
      throw Error(LC_STATUS_UNSUPPORTED,
                  "linkcell: the library has no rows ordered by index");
    }
    Visit<F> state{visit, nullptr};
    return finish(lib_->ops.rows_by_index(grid, begin, end, half ? 1 : 0,
                                          &RowGrid::trampoline<F>, &state),
                  state.thrown);
  }

  /// Visit the row of point `i`, as `for_rows(i, i + 1, half, visit)`.
  template <typename F>
  bool for_point(std::size_t i, bool half, F &&visit) const {
    lc_row_grid *grid = handle();
    need_stop<F>();
    Visit<F> state{visit, nullptr};
    return finish(lib_->ops.point(grid, i, half ? 1 : 0,
                                  &RowGrid::trampoline<F>, &state),
                  state.thrown);
  }

  /// Visit point `i` at a radius up to this grid's cutoff. The boundary
  /// convention, image shifts, and stop semantics are those of `for_point`.
  template <typename F>
  bool for_point_within(std::size_t i, double radius, bool half,
                        F &&visit) const {
    lc_row_grid *grid = handle();
    need_stop<F>();
    Visit<F> state{visit, nullptr};
    return finish(lc_row_point_within(grid, i, radius, half ? 1 : 0,
                                         &RowGrid::trampoline<F>, &state),
                  state.thrown);
  }

  /// As `for_point_within`, with squared distances above `inner_squared`.
  template <typename F>
  bool for_point_shell(std::size_t i, double inner_squared, double radius,
                       bool half, F &&visit) const {
    lc_row_grid *grid = handle();
    need_stop<F>();
    Visit<F> state{visit, nullptr};
    return finish(lc_row_point_shell(grid, i, inner_squared, radius, half ? 1 : 0,
                                     &RowGrid::trampoline<F>, &state),
                  state.thrown);
  }

  /// As `for_point`, skipping bins that cannot cut `[lower, upper]` in
  /// the `site - image` frame. The three doubles are read for this call
  /// and are not kept. A null or NaN bound is the unclipped walk.
  template <typename F>
  bool for_point(std::size_t i, bool half, const double lower[3],
                 const double upper[3], F &&visit) const {
    lc_row_grid *grid = handle();
    need_stop<F>();
    Visit<F> state{visit, nullptr};
    return finish(lc_row_point_clip(grid, i, half ? 1 : 0, lower, upper,
                                    &RowGrid::trampoline<F>, &state),
                  state.thrown);
  }

  /// As `for_point_within`, with the box of the clipped `for_point`.
  template <typename F>
  bool for_point_within(std::size_t i, double radius, bool half,
                        const double lower[3], const double upper[3],
                        F &&visit) const {
    lc_row_grid *grid = handle();
    need_stop<F>();
    Visit<F> state{visit, nullptr};
    return finish(lc_row_point_within_clip(grid, i, radius, half ? 1 : 0, lower,
                                           upper, &RowGrid::trampoline<F>, &state),
                  state.thrown);
  }

  /// As `for_point_shell`, with the box of the clipped `for_point`.
  template <typename F>
  bool for_point_shell(std::size_t i, double inner_squared, double radius,
                       bool half, const double lower[3], const double upper[3],
                       F &&visit) const {
    lc_row_grid *grid = handle();
    need_stop<F>();
    Visit<F> state{visit, nullptr};
    return finish(lc_row_point_shell_clip(grid, i, inner_squared, radius, half ? 1 : 0,
                                          lower, upper, &RowGrid::trampoline<F>, &state),
                  state.thrown);
  }

  /// A cursor at the first entry of the row of point `begin`, for the
  /// half list when `half` is set.
  [[nodiscard]] RowCursor cursor(std::size_t begin, bool half) const {
    lc_row_cursor raw{};
    check(lib_->ops.cursor(handle(), begin, half ? 1 : 0, &raw),
          "row grid cursor failed");
    return from_c(raw);
  }

  /// Append row entries to `out`, from `cursor` up to the row of point
  /// `end`, at most `most` of them, and move `cursor` past them. Returns
  /// how many were appended. The entries and their order are those of
  /// `for_rows` for the cursor's list. The read is done when
  /// `cursor.point == end`. A caller that handles many rows reads a
  /// buffer at a time this way, with one call into the library per
  /// block of rows and none per entry.
  ///
  /// `out` and `cursor` change together: after a throw, from the library
  /// or from `out` growing, both are as they were before the call.
  /// Throws `Error` with `LC_STATUS_STALE` for a cursor made before the
  /// last `update`, or by another grid.
  std::size_t fill_rows(RowCursor &cursor, std::size_t end,
                        std::vector<Row> &out, std::size_t most) const {
    lc_row_grid *grid = handle();
    const std::size_t base = out.size();
    lc_row block[64];
    lc_row_cursor at = to_c(cursor);
    std::size_t appended = 0;
    try {
      while (appended < most && at.point < end) {
        const std::size_t want = std::min<std::size_t>(64, most - appended);
        std::uint64_t got = 0;
        const auto prev_point = at.point;
        const auto prev_entry = at.entry;
        check(lib_->ops.fill(grid, &at, end, block, want, &got),
              "row grid fill failed");
        if (got > want) {
          throw Error("linkcell: row grid fill wrote past the block");
        }
        if (got == 0 && at.point == prev_point && at.entry == prev_entry) {
          throw Error("linkcell: row grid fill made no progress");
        }
        for (std::uint64_t k = 0; k < got; ++k) {
          out.push_back(to_row(block[k]));
        }
        appended += static_cast<std::size_t>(got);
      }
      if (appended == 0) {
        // Nothing was read: the cursor and the range are still checked.
        std::uint64_t got = 0;
        check(lib_->ops.fill(grid, &at, end, nullptr, 0, &got),
              "row grid fill failed");
      }
    } catch (...) {
      out.resize(base);
      throw;
    }
    cursor = from_c(at);
    return appended;
  }

private:
  RowGrid() = default;

  void release() noexcept {
    if (grid_ != nullptr) {
      lib_->ops.free(grid_);
      grid_ = nullptr;
    }
  }

  // The handle, or a throw for a grid that was moved from.
  lc_row_grid *handle() const {
    if (grid_ == nullptr) {
      throw Error(LC_STATUS_NULL, "linkcell: the row grid was moved from");
    }
    return grid_;
  }

  static lc_row_build build_args(const double *xyz, std::size_t n,
                                 const lc_cell &cell, const RowQuery &query,
                                 const std::int32_t *mask) noexcept {
    lc_row_build args{};
    args.size = static_cast<std::uint32_t>(sizeof args);
    args.boundary = query.closed ? LC_BOUNDARY_CLOSED : LC_BOUNDARY_STRICT;
    args.xyz = xyz;
    args.n = n;
    args.cell = &cell;
    args.mask = mask;
    args.cutoff = query.cutoff;
    args.skin = query.skin;
    args.bin_edge = query.cell_hint;
    for (std::size_t axis = 0; axis < 3; ++axis) {
      args.periodic[axis] = query.periodic[axis] ? 1 : 0;
    }
    args.exclude_self_images = query.exclude_self_images ? 1 : 0;
    return args;
  }

  static Row to_row(const lc_row &raw) noexcept {
    Row row;
    row.i = static_cast<std::size_t>(raw.i);
    row.j = static_cast<std::size_t>(raw.j);
    row.shift = {raw.shift[0], raw.shift[1], raw.shift[2]};
    row.vector = {raw.vector[0], raw.vector[1], raw.vector[2]};
    row.dist2 = raw.dist2;
    return row;
  }

  static lc_row_cursor to_c(const RowCursor &cursor) noexcept {
    lc_row_cursor raw{};
    raw.point = cursor.point;
    raw.entry = cursor.entry;
    raw.epoch = cursor.epoch;
    raw.half = cursor.half ? 1u : 0u;
    return raw;
  }

  static RowCursor from_c(const lc_row_cursor &raw) noexcept {
    RowCursor cursor;
    cursor.point = static_cast<std::size_t>(raw.point);
    cursor.entry = static_cast<std::size_t>(raw.entry);
    cursor.epoch = raw.epoch;
    cursor.half = raw.half != 0;
    return cursor;
  }

  template <typename F> struct Visit {
    F &visit;
    std::exception_ptr thrown;
  };

  // A visitor returns void or bool. An int would read as a C status,
  // where nonzero stops, and as a bool, where nonzero goes on.
  template <typename F> void need_stop() const {
    using Result = std::invoke_result_t<F &, const Row &>;
    static_assert(std::is_void_v<Result> || std::is_same_v<Result, bool>,
                  "a row visitor returns void, or bool with false to stop");
    if (!std::is_void_v<Result> && !lib_->caps.row_stop) {
      throw Error(LC_STATUS_UNSUPPORTED,
                  "linkcell: the library cannot stop a walk");
    }
  }

  // The C callback of a walk. The closure is called through `user`, so
  // the compiler sees its body here. An exception must not cross the C
  // frames of the walk, so it is kept and rethrown by `finish`; once one
  // is kept the visitor is not called again, whether or not the library
  // honours the stop.
  template <typename F>
  static std::int32_t trampoline(void *user, const lc_row *raw) noexcept {
    auto *state = static_cast<Visit<F> *>(user);
    if (state->thrown) {
      return 1;
    }
    try {
      const Row row = to_row(*raw);
      if constexpr (std::is_void_v<std::invoke_result_t<F &, const Row &>>) {
        state->visit(row);
        return 0;
      } else {
        return state->visit(row) ? 0 : 1;
      }
    } catch (...) {
      state->thrown = std::current_exception();
      return 1;
    }
  }

  bool finish(std::int32_t status, const std::exception_ptr &thrown) const {
    if (thrown) {
      std::rethrow_exception(thrown);
    }
    if (status == LC_STATUS_OK) {
      return true;
    }
    if (status == LC_STATUS_STOPPED) {
      return false;
    }
    fail(status, "row grid walk failed");
  }

  // Throws the failure `status`, with the library's message copied
  // before any other call can replace it.
  [[noreturn]] void fail(std::int32_t status, const char *what) const {
    const char *msg = lib_->ops.last_error();
    throw Error(status, msg != nullptr ? std::string(msg)
                                       : std::string("linkcell: ") + what);
  }

  void check(std::int32_t status, const char *what) const {
    if (status != LC_STATUS_OK) {
      fail(status, what);
    }
  }

  const detail::RowLibrary *lib_ = nullptr;
  lc_row_grid *grid_ = nullptr;
};

[[nodiscard]] inline const char *version() noexcept { return lc_version(); }

/// Fractional bins and a point count per bin.
struct CellGrid {
  int nx = 0;
  int ny = 0;
  int nz = 0;
  std::array<double, 3> bin_width{};
  std::vector<std::uint64_t> weight;

  [[nodiscard]] std::size_t ncell() const noexcept { return weight.size(); }
};

/// Periodic adjacency. Each undirected pair is two arcs of one weight.
struct CellGraph {
  CellGrid grid;
  std::vector<std::uint32_t> offsets;
  std::vector<std::uint32_t> neighbor;
  std::vector<std::uint64_t> edge_weight;
};

/// Domain id of each cell. `method` matches `lc_partition`.
/// `balance <= 0` (including `-INFINITY`) selects
/// `1 + parts * w_max / total`, where `w_max` is the heaviest cell
/// weight and `total` is the sum of the cell weights. `NaN`,
/// `+INFINITY`, and a value in `(0, 1)` are rejected, as is a value
/// that scales past `UINT64_MAX`.
/// `device` asks for the CUDA curve split.
[[nodiscard]] inline std::vector<int>
partition(const double *xyz, std::size_t n, const Cell &cell, double cutoff,
          std::size_t parts, int method = 4, const int *mask = nullptr,
          double cell_hint = 0.0, double balance = 0.0, bool device = false) {
  if (n == 0 || xyz == nullptr) {
    throw Error("no points");
  }
  if (method < 0 || method > 255) {
    throw Error("linkcell: partition method does not fit in a uint8");
  }
  const lc_cell raw = cell.raw();
  std::size_t ncell = 0;
  const int query = lc_partition(
      xyz, detail::to_c_count(n, "n"), &raw, cutoff, mask, cell_hint, parts,
      static_cast<std::uint8_t>(method), balance, device ? 1 : 0, nullptr, 0,
      &ncell);
  if (query != 0) {
    const char *msg = lc_last_error();
    throw Error(query, msg ? std::string(msg) : std::string("linkcell: partition failed"));
  }
  if (ncell == 0) {
    return {};
  }
  std::vector<int> out(ncell);
  std::size_t wrote = 0;
  const int fill = lc_partition(
      xyz, detail::to_c_count(n, "n"), &raw, cutoff, mask, cell_hint, parts,
      static_cast<std::uint8_t>(method), balance, device ? 1 : 0, out.data(),
      ncell, &wrote);
  if (fill != 0) {
    const char *msg = lc_last_error();
    throw Error(fill, msg ? std::string(msg) : std::string("linkcell: partition failed"));
  }
  if (wrote > ncell) {
    throw Error("linkcell: partition wrote past its buffer");
  }
  out.resize(wrote);
  return out;
}

/// Bin radii for `cutoff * depth`.
[[nodiscard]] inline std::array<std::uint32_t, 3>
halo_width(double cutoff, std::uint32_t depth,
           const std::array<double, 3> &bin_width) {
  std::array<std::uint32_t, 3> out{};
  const int status = lc_halo_width(cutoff, depth, bin_width.data(), out.data());
  if (status != 0) {
    const char *msg = lc_last_error();
    throw Error(status, msg ? std::string(msg) : std::string("linkcell: halo width failed"));
  }
  return out;
}

/// Ghost cell ids of `domain`.
[[nodiscard]] inline std::vector<int>
halo(const std::array<int, 3> &nxyz, const std::vector<int> &assign, int domain,
     const std::array<std::uint32_t, 3> &width) {
  std::size_t count = 0;
  const int query =
      lc_halo(nxyz.data(), assign.data(), assign.size(), domain, width.data(),
              nullptr, 0, &count);
  if (query != 0) {
    const char *msg = lc_last_error();
    throw Error(query, msg ? std::string(msg) : std::string("linkcell: halo failed"));
  }
  std::vector<int> out(count);
  if (count == 0) {
    return out;
  }
  std::size_t wrote = 0;
  const int fill =
      lc_halo(nxyz.data(), assign.data(), assign.size(), domain, width.data(),
              out.data(), count, &wrote);
  if (fill != 0) {
    const char *msg = lc_last_error();
    throw Error(fill, msg ? std::string(msg) : std::string("linkcell: halo failed"));
  }
  out.resize(wrote);
  return out;
}

} // namespace linkcell

#endif
