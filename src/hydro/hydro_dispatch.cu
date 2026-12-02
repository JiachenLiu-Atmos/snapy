// torch
#include <ATen/Dispatch.h>
#include <ATen/cuda/CUDAContext.h>
#include <ATen/native/ReduceOpsUtils.h>
#include <c10/cuda/CUDAGuard.h>

#include <ATen/cuda/detail/OffsetCalculator.cuh>
#include <ATen/native/cuda/Reduce.cuh>
#include <ATen/native/cuda/block_reduce.cuh>

// snap
#include "hydro_dispatch.hpp"
#include "hydro_ref_x1_impl.h"

namespace snap {

// The stage flush already sums the posted segment. Write one subtotal per
// block so a face mask can use many SMs without a second launch.
constexpr int kMaskThreads = 256;
template <typename Offsets>
__global__ void count_mask_partials_kernel(const bool* mask, uint32_t n,
                                           int64_t* out, Offsets offsets) {
  __shared__ int warp_counts[kMaskThreads / 32];
  int local = 0;
  for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n;
       i += gridDim.x * blockDim.x)
    local += mask[offsets.get(i)[0]];
  auto sum = at::native::cuda_utils::BlockReduceSum(local, warp_counts);
  if (threadIdx.x == 0) out[blockIdx.x] = sum;
}

void count_mask_cuda(at::Tensor const& mask, at::Tensor slot) {
  at::cuda::CUDAGuard guard(mask.device());
  if (slot.numel() > 1) {
    auto launch = [&](auto offsets) {
      count_mask_partials_kernel<<<slot.numel(), kMaskThreads, 0,
                                   at::cuda::getCurrentCUDAStream()>>>(
          mask.data_ptr<bool>(), mask.numel(), slot.data_ptr<int64_t>(),
          offsets);
    };
    if (mask.is_contiguous()) {
      launch(TrivialOffsetCalculator<1>{});
    } else {
      auto iter = at::TensorIteratorConfig().add_const_input(mask).build();
      launch(make_offset_calculator<1>(iter));
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return;
  }
  auto iter = at::native::make_reduction("count_mask", slot, mask, {}, false,
                                         at::kBool, at::kLong);
  auto sum = [] GPU_LAMBDA(int64_t a, int64_t b) -> int64_t { return a + b; };
  at::native::gpu_reduce_kernel<bool, int64_t>(
      iter, at::native::func_wrapper<int64_t>(sum));
}

// One thread evaluates the x1 stencil for all five rows at a horizontal
// face, reusing both neighbouring mass fluxes. The explicit roundings match
// the individual ATen operations, including the wide pressure correction.
__global__ void dry_covariance_kernel(const float* w, const float* enth,
                                      const double* pressure, const double* x1v,
                                      const float* moment, const double* shift,
                                      float* out, int64_t cells, int n,
                                      int normal, int il, int iu) {
  int64_t j = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (j >= cells) return;
  int i = j % n;
  if (i == 0 || i == n - 1) {
    for (int v = 0; v < ICY; ++v) out[v * cells + j] = 0.f;
    return;
  }

  auto rho = w + IDN * cells, un = w + normal * cells;
  float width = static_cast<float>(x1v[i + 1] - x1v[i - 1]);
  float ds = -static_cast<float>(shift[i]);
  float ml = __fmul_rn(rho[j - 1], un[j - 1]);
  float mr = __fmul_rn(rho[j + 1], un[j + 1]);
  out[IDN * cells + j] = ds * ((mr - ml) / width);
  float dh = (enth[j + 1] / rho[j + 1] - enth[j - 1] / rho[j - 1]) / width;
  float du = (un[j + 1] - un[j - 1]) / width;
  float de =
      (__fmul_rn(enth[j + 1], un[j + 1]) - __fmul_rn(enth[j - 1], un[j - 1])) /
      width;
  out[IPR * cells + j] =
      __fmul_rn((moment[i] * rho[j]) * dh, du) + __fmul_rn(ds, de);

  for (int v = IVX; v <= IVZ; ++v) {
    auto u = w + v * cells;
    float slope = (__fmul_rn(mr, u[j + 1]) - __fmul_rn(ml, u[j - 1])) / width;
    float value = __fmul_rn(ds, slope);
    if (v == normal) {
      // At an interior wall the pressure slope reads only physical cells.
      int l = (i == il && i != iu) ? 0 : -1, r = i == iu ? 0 : 1;
      double dp =
          (pressure[j + r] - pressure[j + l]) / (x1v[i + r] - x1v[i + l]);
      value = static_cast<float>(double(value) - __dmul_rn(shift[i], dp));
    }
    out[v * cells + j] = value;
  }
}

void dry_covariance_cuda(const at::Tensor& w, const at::Tensor& enth,
                         const at::Tensor& pressure, const at::Tensor& x1v,
                         const at::Tensor& moment, const at::Tensor& shift,
                         at::Tensor& out, int normal, int il, int iu) {
  at::cuda::CUDAGuard guard(w.device());
  auto cells = pressure.numel();
  if (!cells) return;
  dry_covariance_kernel<<<(cells + 255) / 256, 256, 0,
                          at::cuda::getCurrentCUDAStream()>>>(
      w.data_ptr<float>(), enth.data_ptr<float>(), pressure.data_ptr<double>(),
      x1v.data_ptr<double>(), moment.data_ptr<float>(),
      shift.data_ptr<double>(), out.data_ptr<float>(), cells, w.size(-1),
      normal, il, iu);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template <typename T>
__global__ void hydro_pressure_scan_x1_cuda_kernel(
    T const* rho, T const* dx1f, T const* anchor, T* lo, T* hi,
    int columns, int nc1, int iu, T grav) {
  int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c < columns)
    hydro_ref_x1_pressure_scan_impl<T, false>(rho, dx1f, anchor[c], lo, hi,
                                             c, nc1, iu, grav);
}

void hydro_pressure_scan_x1_cuda(
    torch::Tensor const& rho, torch::Tensor const& dx1f,
    torch::Tensor const& anchor, torch::Tensor const& lo,
    torch::Tensor const& hi, int iu, double grav) {
  at::cuda::CUDAGuard guard(rho.device());
  int nc1 = rho.size(-1), columns = rho.numel() / nc1;
  auto stream = at::cuda::getCurrentCUDAStream();
  AT_DISPATCH_FLOATING_TYPES(rho.scalar_type(), "hydro_pressure_scan_x1_cuda", [&] {
    hydro_pressure_scan_x1_cuda_kernel<<<(columns + 127) / 128, 128, 0, stream>>>(
        rho.data_ptr<scalar_t>(), dx1f.data_ptr<scalar_t>(),
        anchor.data_ptr<scalar_t>(), lo.data_ptr<scalar_t>(), hi.data_ptr<scalar_t>(),
        columns, nc1, iu, scalar_t(grav));
  });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template <typename T>
__global__ void hydro_ref_x1_cuda_kernel(T const *w, T const *dx1f,
                                         T const *anchor, T *psf_lo, T *psf_hi,
                                         T *pref, T *dsf, T *dref, int ncolumns,
                                         int nc1, int iu, T grav, int x1_grid,
                                         bool phys_in, bool phys_out,
                                         bool wall_clamp, T const *rows) {
  int column = blockIdx.x;

  if (threadIdx.x == 0) {
    hydro_ref_x1_scan_impl(w, dx1f, anchor, psf_lo, psf_hi, column, ncolumns,
                           nc1, iu, grav);
  }
  __syncthreads();

  for (int i = threadIdx.x; i < nc1; i += blockDim.x) {
    hydro_ref_x1_cell_impl(w, dx1f, psf_lo, psf_hi, pref, dsf, dref, column, i,
                           ncolumns, nc1, iu, grav, x1_grid, phys_in, phys_out,
                           wall_clamp, rows);
  }
}

template <typename T>
__global__ void uniform_split_tile_kernel(const double* rho, const double* p,
                                          const T* dr, const T* dp,
                                          const double* dx, double* out,
                                          bool shared_rho, bool shared_p, int n,
                                          int iu, double g, bool inner,
                                          bool outer, bool clamp) {
  extern __shared__ double buf[];
  UniformSplitColumn col(reinterpret_cast<SRS*>(buf), n);
  int64_t k = int64_t(blockIdx.x) * n;
  int i = threadIdx.x;
  if (i < n) {
    col.dx[i] = dx[i];
    col.w[IDN * n + i] = {rho[(shared_rho ? 0 : k) + i], dr[k + i]};
    col.w[IPR * n + i] = {p[(shared_p ? 0 : k) + i], dp[k + i]};
  }
  __syncthreads();
  if (i < n) col.pref[i] = SRS(g) * col.w[IDN * n + i] * col.dx[i];
  for (int j = i - 2; j < n + 2; j += blockDim.x)
    col.ratio(j, iu, inner, outer, clamp);
  __syncthreads();
  if (i < n) col.smooth(i, iu, inner, outer, clamp);
  if (i == 0) col.scan(iu, g);
  __syncthreads();
  if (i < n)
    col.cell(i, iu, g, inner, outer, clamp, out + k, int64_t(gridDim.x) * n);
}

void uniform_split_cuda(const torch::Tensor& rho, const torch::Tensor& p,
                        const torch::Tensor& dr, const torch::Tensor& dp,
                        const torch::Tensor& dx, const torch::Tensor& result,
                        int iu, double g, bool inner, bool outer, bool clamp) {
  at::cuda::CUDAGuard guard(dr.device());
  int n = dx.numel();
  AT_DISPATCH_FLOATING_TYPES(dr.scalar_type(), "uniform_split_cuda", [&] {
    uniform_split_tile_kernel<<<dr.numel() / n, ((n + 31) / 32) * 32,
                                (IPR + 7) * n * sizeof(SRS),
                                at::cuda::getCurrentCUDAStream()>>>(
        rho.data_ptr<double>(), p.data_ptr<double>(), dr.data_ptr<scalar_t>(),
        dp.data_ptr<scalar_t>(), dx.data_ptr<double>(),
        result.data_ptr<double>(), rho.numel() == n, p.numel() == n, n, iu, g,
        inner, outer, clamp);
  });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void hydro_ref_x1_cuda(torch::Tensor const& w, torch::Tensor const& dx1f,
                       torch::Tensor const& anchor, torch::Tensor const& psf_lo,
                       torch::Tensor const& psf_hi, torch::Tensor const& pref,
                       torch::Tensor const& dsf, torch::Tensor const& dref,
                       int iu, double grav, int x1_grid, bool phys_in,
                       bool phys_out, bool wall_clamp,
                       torch::Tensor const& rows) {
  TORCH_CHECK(x1_grid != kX1RefStretched || rows.defined(),
              "hydro_ref_x1: a stretched x1 needs its six-face rows");
  TORCH_CHECK(!rows.defined() || (rows.device() == w.device() &&
                                  rows.scalar_type() == w.scalar_type() &&
                                  rows.is_contiguous()),
              "hydro_ref_x1: the stretched rows must be contiguous and on the "
              "state's own device and dtype; got ",
              rows.device(), "/", rows.scalar_type(), " against ", w.device(),
              "/", w.scalar_type());

  at::cuda::CUDAGuard device_guard(w.device());
  int ncolumns = w.size(1) * w.size(2);
  int nc1 = w.size(3);
  int threads = std::min(256, (nc1 + 31) / 32 * 32);
  int blocks = ncolumns;
  auto stream = at::cuda::getCurrentCUDAStream();

  // A trailing pair dimension selects finite-increment reference arithmetic.
  if (w.dim() == 5) {
    TORCH_CHECK(w.scalar_type() == torch::kFloat64 && w.size(4) == 2,
                "split reference requires packed FP64 pairs");
    auto ptr = [](torch::Tensor const& t) -> SRS* {
      return t.defined() ? reinterpret_cast<SRS*>(t.data_ptr<double>()) : nullptr;
    };
    hydro_ref_x1_cuda_kernel<<<blocks, threads, 0, stream>>>(
        ptr(w), ptr(dx1f), ptr(anchor), ptr(psf_lo), ptr(psf_hi), ptr(pref),
        ptr(dsf), ptr(dref), ncolumns, nc1, iu, SRS(grav), x1_grid, phys_in,
        phys_out, wall_clamp, ptr(rows));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return;
  }
  AT_DISPATCH_FLOATING_TYPES(w.scalar_type(), "hydro_ref_x1_cuda", [&] {
    auto anchor_ptr = anchor.defined() ? anchor.data_ptr<scalar_t>() : nullptr;
    auto rows_ptr = rows.defined() ? rows.data_ptr<scalar_t>() : nullptr;
    hydro_ref_x1_cuda_kernel<<<blocks, threads, 0, stream>>>(
        w.data_ptr<scalar_t>(), dx1f.data_ptr<scalar_t>(), anchor_ptr,
        psf_lo.data_ptr<scalar_t>(), psf_hi.data_ptr<scalar_t>(),
        pref.data_ptr<scalar_t>(), dsf.data_ptr<scalar_t>(),
        dref.data_ptr<scalar_t>(), ncolumns, nc1, iu, scalar_t(grav), x1_grid,
        phys_in, phys_out, wall_clamp, rows_ptr);
  });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace snap

namespace at::native {

REGISTER_CUDA_DISPATCH(call_dry_covariance, &snap::dry_covariance_cuda);
REGISTER_CUDA_DISPATCH(call_count_mask, &snap::count_mask_cuda);

REGISTER_CUDA_DISPATCH(call_hydro_pressure_scan_x1, &snap::hydro_pressure_scan_x1_cuda);
REGISTER_CUDA_DISPATCH(call_uniform_split, &snap::uniform_split_cuda);
REGISTER_CUDA_DISPATCH(call_hydro_ref_x1, &snap::hydro_ref_x1_cuda);

} // namespace at::native
