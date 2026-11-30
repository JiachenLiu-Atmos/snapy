// torch
#include <ATen/Dispatch.h>
#include <ATen/TensorIterator.h>
#include <c10/cuda/CUDAGuard.h>

#include <algorithm>
#include <limits>

// snap
#include <snap/utils/loops.cuh>

#include "recon_dispatch.hpp"
#include "recon_line.cuh"
#include "x1_rows.hpp"

namespace snap {

// One launcher for every stencil scheme: one block per line, or tiles
// for a long line (lane-c-notes.md)
template <Scheme S, bool Nu>
void recon_line_cuda(at::TensorIterator& iter, at::Tensor rows, int dim,
                     bool scale, char const* what, int face_offset) {
  constexpr int Stencil = SchemeTraits<S>::stencil;
  constexpr int NCoeff =
      Nu ? SchemeTraits<S>::ncoeff_nu : SchemeTraits<S>::ncoeff;
  using Op = ReconOp<S, Nu>;

  at::cuda::CUDAGuard device_guard(iter.device());
  if constexpr (Nu) {
    TORCH_CHECK(dim == iter.input().dim() - 1,
                "per-face rows require the x1 dimension");
    x1_coeffs_check_rows(iter.input().size(dim) - Stencil + 1, rows, NCoeff,
                         what);
  }

  AT_DISPATCH_FLOATING_TYPES(iter.common_dtype(), "recon_line_cuda", [&]() {
    int stride_in1 = at::native::ensure_nonempty_stride(iter.input(), dim);
    int stride_in2 = at::native::ensure_nonempty_stride(iter.input(), 0);

    int stride_out1 = at::native::ensure_nonempty_stride(iter.output(), dim);
    int stride_out2 = at::native::ensure_nonempty_stride(iter.output(), 0);

    int nvar = at::native::ensure_nonempty_size(iter.output(), 0);
    auto c = rows.data_ptr<scalar_t>();
    int64_t nline64 = at::native::ensure_nonempty_size(iter.input(), dim);
    int64_t nshared = Nu ? 0 : rows.numel();
    size_t shared = 0;
    int tile = recon_tile_width(nline64, nvar, Stencil, Nu ? 0 : NCoeff,
                                sizeof(scalar_t), &shared);

    if (tile == 0) {
      int per =
          native::stencil_vars_per_launch(nline64, nshared, sizeof(scalar_t));
      for (int v0 = 0; v0 < nvar; v0 += per) {
        int nv = std::min(per, nvar - v0);
        int64_t off_in = static_cast<int64_t>(v0) * stride_in2;
        int64_t off_out = static_cast<int64_t>(v0) * stride_out2;
        native::stencil_kernel<scalar_t, 2>(
            iter, dim, nshared,
            [=] __device__(char* const data[2], unsigned int strides[2],
                           scalar_t* smem) {
              auto out =
                  reinterpret_cast<scalar_t*>(data[0] + strides[0]) + off_out;
              auto w =
                  reinterpret_cast<scalar_t*>(data[1] + strides[1]) + off_in;
              recon_line_block<scalar_t, Stencil, NCoeff, Op, Nu>(
                  out, w, c, nv, stride_in1, stride_in2, stride_out1,
                  stride_out2, scale, smem, face_offset);
            },
            nv);
      }
      return;
    }

    if constexpr (!Nu) TORCH_CHECK(rows.numel() == NCoeff);
    int nline = static_cast<int>(nline64);
    stencil_kernel_tiled<scalar_t, 2>(
        iter, dim, tile, shared,
        [=] __device__(char* const data[2], unsigned int strides[2],
                       scalar_t* smem) {
          auto out = reinterpret_cast<scalar_t*>(data[0] + strides[0]);
          auto w = reinterpret_cast<scalar_t*>(data[1] + strides[1]);
          recon_line_tiled<scalar_t, Stencil, NCoeff, Op, Nu>(
              out, w, c, nvar, stride_in1, stride_in2, stride_out1, stride_out2,
              scale, nline, smem, face_offset);
        });
  });
}

static void dispatch_recon(at::TensorIterator& iter, at::Tensor rows, int dim,
                           int scheme, bool scale, int64_t row_stride,
                           int face_offset) {
  switch (static_cast<Scheme>(scheme)) {
    case Scheme::cp3:
      return recon_line_cuda<Scheme::cp3, false>(iter, rows, dim, false, "cp3",
                                                 face_offset);
    case Scheme::weno3:
      return recon_line_cuda<Scheme::weno3, false>(iter, rows, dim, scale,
                                                   "weno3", face_offset);
    case Scheme::cp5:
      if (row_stride) {
        return recon_line_cuda<Scheme::cp5, true>(iter, rows, dim, false,
                                                  "poly5_nu", face_offset);
      }
      return recon_line_cuda<Scheme::cp5, false>(iter, rows, dim, false, "cp5",
                                                 face_offset);
    case Scheme::weno5:
      if (row_stride) {
        return recon_line_cuda<Scheme::weno5, true>(iter, rows, dim, scale,
                                                    "weno5_nu", face_offset);
      }
      return recon_line_cuda<Scheme::weno5, false>(iter, rows, dim, scale,
                                                   "weno5", face_offset);
    default:
      TORCH_CHECK(false, "[call_recon] scheme ", scheme,
                  " has no stencil kernel");
  }
}

void call_recon_cuda(at::TensorIterator& iter, at::Tensor rows, int dim,
                     int scheme, bool scale, int64_t row_stride) {
  dispatch_recon(iter, rows, dim, scheme, scale, row_stride, -1);
}

void call_padded_recon_cuda(at::TensorIterator& iter, at::Tensor rows, int dim,
                            int scheme, bool scale, int face_offset,
                            bool per_face) {
  dispatch_recon(iter, rows, dim, scheme, scale, per_face ? rows.size(1) : 0,
                 face_offset);
}

void restore_split_face_cuda(at::TensorIterator& iter) {
  at::cuda::CUDAGuard guard(iter.device());
  if (!iter.can_use_32bit_indexing()) {
    for (auto& sub : iter.with_32bit_indexing()) restore_split_face_cuda(sub);
    return;
  }
  native::gpu_kernel<9>(
      iter, [] GPU_LAMBDA(char* const data[9], unsigned int offsets[9]) {
        auto& p = *reinterpret_cast<float*>(data[0] + offsets[0]);
        auto& rho = *reinterpret_cast<float*>(data[1] + offsets[1]);
        auto wide = [&](int i) {
          return *reinterpret_cast<const double*>(data[i] + offsets[i]);
        };
        double gauge = wide(6), delta = wide(5);
        double total_rho = rho + wide(7);
        bool good_p = (p + wide(4)) + gauge > 0.;
        bool good_rho = total_rho > 0.;
        p = good_p ? p + delta : delta - gauge;
        rho = good_rho ? total_rho : wide(8);
        *reinterpret_cast<bool*>(data[2] + offsets[2]) = !good_p;
        *reinterpret_cast<bool*>(data[3] + offsets[3]) = !good_rho;
      });
}

}  // namespace snap

namespace at::native {

REGISTER_CUDA_DISPATCH(call_restore_split_face, &snap::restore_split_face_cuda);
REGISTER_CUDA_DISPATCH(call_padded_recon, &snap::call_padded_recon_cuda);
REGISTER_CUDA_DISPATCH(call_recon, &snap::call_recon_cuda);

}  // namespace at::native
