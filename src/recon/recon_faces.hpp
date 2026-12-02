#pragma once

#include <ATen/Dispatch.h>
#include <snap/snap.h>

#include <cstdint>
#include <type_traits>

#include "x1_rows.hpp"

namespace snap {

// A cell owns both of its faces, including the ghost slots copied from them.
// Each side of a variable-group slice has its own contiguous data pointer.
template <Scheme S, typename T, bool Compact>
struct ReconstructCell {
  static constexpr bool wenoz = S == Scheme::wenoz;
  const T *input;
  T *minus;
  T *plus;
  int stride, length;
  bool scale;
  const T *cm, *cp;
  int row_stride;
  bool nonnegative;
  bool standard_z = false;

  DISPATCH_MACRO bool standard_coefficient(int j,
                                           const UniformWeno5 &standard) const {
    return cm[j] == T(standard(j, false)) && cp[j] == T(standard(j, true));
  }

  DISPATCH_MACRO void operator()(int idx) const {
    (*this)(idx, (idx / stride) % length);
  }

  DISPATCH_MACRO void operator()(int idx, int center) const {
    constexpr int width = SchemeTraits<S>::stencil;
    constexpr int radius = width / 2;
    if (center < radius || center >= length - radius) return;
    const T *first = input + idx - radius * stride;
    T m, p;
    if constexpr (S == Scheme::dc) {
      m = p = *first;
    } else if constexpr (S == Scheme::plm) {
      const T value = first[stride];
      const T dl = value - first[0], dr = first[2 * stride] - value;
      const T product = dl * dr;
      const T slope = product > 0 ? (T(2) * product) / (dl + dr) : T(0);
      const T half = T(0.5) * slope;
      m = value - half;
      p = value + half;
    } else {
      const auto row = static_cast<int64_t>(center - radius) * row_stride;
      const T *lm = cm + row;
      const T *lp = cp + row;
      if constexpr (S == Scheme::cp3 || S == Scheme::cp5) {
        m = poly_point<T, width>(first, stride, lm);
        p = poly_point<T, width>(first, stride, lp);
      } else {
        if (wenoz && standard_z) {
          wenoz_faces(first, stride, scale, m, p);
        } else {
          T phi[width];
          T vscale = weno_scale<width>(first, stride, scale, phi);
          if (vscale == T(0)) {
            m = p = T(0);
          } else if constexpr (S == Scheme::weno3) {
            m = weno3_weighted(phi, vscale, lm);
            p = weno3_weighted(phi, vscale, lp);
          } else {
            static_assert(S == Scheme::weno5 || S == Scheme::wenoz);
            constexpr bool z = S == Scheme::wenoz;
            m = weno5_weighted<T, z>(phi, vscale, lm);
            p = weno5_weighted<T, z>(phi, vscale, lp);
          }
        }
      }
    }
    if (nonnegative) {
      m = m <= T(0) ? T(0) : m;
      p = p <= T(0) ? T(0) : p;
    }
    if constexpr (Compact) {
      // Remove the stencil overhang from each preceding line and from this one.
      const int lines = idx / (length * stride);
      const int dst = idx - (lines * (width - 1) + radius) * stride;
      minus[dst] = m;
      plus[dst] = p;
    } else {
      const int base = idx - center * stride;
      store_face<width>(minus + base, stride, center, length, 0, m);
      store_face<width>(plus + base, stride, center, length, 1, p);
    }
  }
};

// CPU and CUDA use the same cell operation. The backend supplies the loop.
template <typename Launch>
void launch_recon_faces(const at::Tensor &w, at::Tensor &faces, int dim,
                        int scheme, bool scale, const at::Tensor &cm,
                        const at::Tensor &cp, bool per_face, bool compact,
                        bool nonnegative, Launch launch) {
  const int64_t length = w.size(dim);
  // A contiguous singleton dimension can still have an arbitrary stride.
  const int stride = length == 1 ? 1 : w.stride(dim);
  AT_DISPATCH_FLOATING_TYPES(w.scalar_type(), "recon_faces", [&] {
    auto run = [&](auto tag, auto compact) {
      constexpr Scheme s = decltype(tag)::value;
      constexpr int count = SchemeTraits<s>::ncoeff;
      const scalar_t *m = nullptr, *p = nullptr;
      if constexpr (count > 0) {
        if (per_face) {
          TORCH_CHECK(dim == w.dim() - 1,
                      "per-face rows require the x1 dimension");
          x1_coeffs_check_rows(length - SchemeTraits<s>::stencil + 1, cm, count,
                               "reconstruction");
          x1_coeffs_check_rows(length - SchemeTraits<s>::stencil + 1, cp, count,
                               "reconstruction");
        } else {
          TORCH_CHECK(cm.is_contiguous() && cp.is_contiguous() &&
                          cm.numel() == count && cp.numel() == count,
                      "reconstruction requires two contiguous ", count,
                      "-coefficient tables");
        }
        m = cm.const_data_ptr<scalar_t>();
        p = cp.const_data_ptr<scalar_t>();
      }
      if (faces.numel() == 0) return;
      auto *out = faces.data_ptr<scalar_t>();
      launch(ReconstructCell<s, scalar_t, decltype(compact)::value>{
          w.const_data_ptr<scalar_t>(), out + IRT * faces.stride(0),
          out + ILT * faces.stride(0), stride, static_cast<int>(length), scale,
          m, p, per_face ? count : 0, nonnegative});
    };
    auto paired = [&](auto tag) {
      if (compact) return run(tag, std::true_type{});
      return run(tag, std::false_type{});
    };
    switch (static_cast<Scheme>(scheme)) {
      case Scheme::dc:
        return paired(std::integral_constant<Scheme, Scheme::dc>{});
      case Scheme::plm:
        return paired(std::integral_constant<Scheme, Scheme::plm>{});
      case Scheme::cp3:
        return paired(std::integral_constant<Scheme, Scheme::cp3>{});
      case Scheme::weno3:
        return paired(std::integral_constant<Scheme, Scheme::weno3>{});
      case Scheme::cp5:
        return paired(std::integral_constant<Scheme, Scheme::cp5>{});
      case Scheme::weno5:
        return paired(std::integral_constant<Scheme, Scheme::weno5>{});
      case Scheme::wenoz:
        return paired(std::integral_constant<Scheme, Scheme::wenoz>{});
      default:
        TORCH_CHECK(false, "unsupported paired reconstruction scheme ", scheme);
    }
  });
}

}  // namespace snap
