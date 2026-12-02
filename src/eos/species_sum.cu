// torch
#include <ATen/Dispatch.h>
#include <ATen/TensorIterator.h>
#include <c10/cuda/CUDAGuard.h>

// snap
#include <snap/utils/loops.cuh>

#include "eos_dispatch.hpp"

namespace snap {

// round-to-nearest, never contracted into an FMA: the loop's torch kernels
// round every product and every sum
__device__ inline double mul_rn(double a, double b) { return __dmul_rn(a, b); }
__device__ inline float mul_rn(float a, float b) { return __fmul_rn(a, b); }
__device__ inline double add_rn(double a, double b) { return __dadd_rn(a, b); }
__device__ inline float add_rn(float a, float b) { return __fadd_rn(a, b); }
__device__ inline double sub_rn(double a, double b) { return __dsub_rn(a, b); }
__device__ inline float sub_rn(float a, float b) { return __fsub_rn(a, b); }

// each cell walks its species in the loop's order (species_sum.hpp)
void species_sum_cuda(at::TensorIterator& iter, int form, int64_t ny,
                      int64_t sy, int64_t sc) {
  at::cuda::CUDAGuard device_guard(iter.device());
  AT_DISPATCH_FLOATING_TYPES(iter.common_dtype(), "species_sum_cuda", [&]() {
    using T = scalar_t;
    if (form == 0) {  // dot: y0*c0, then + yk*ck
      native::gpu_kernel<3>(
          iter, [=] __device__(char* const data[3], unsigned int off[3]) {
            auto y = reinterpret_cast<T const*>(data[1] + off[1]);
            auto c = reinterpret_cast<T const*>(data[2] + off[2]);
            T a = mul_rn(y[0], c[0]);
            for (int64_t k = 1; k < ny; ++k)
              a = add_rn(a, mul_rn(y[k * sy], c[k * sc]));
            *reinterpret_cast<T*>(data[0] + off[0]) = a;
          });
    } else {  // total: y0, then + yk; complement: 1, then - yk
      native::gpu_kernel<2>(
          iter, [=] __device__(char* const data[2], unsigned int off[2]) {
            auto y = reinterpret_cast<T const*>(data[1] + off[1]);
            T a = form == 1 ? y[0] : T(1);
            for (int64_t k = form == 1 ? 1 : 0; k < ny; ++k)
              a = form == 1 ? add_rn(a, y[k * sy]) : sub_rn(a, y[k * sy]);
            *reinterpret_cast<T*>(data[0] + off[0]) = a;
          });
    }
  });
}

}  // namespace snap

namespace at::native {

REGISTER_CUDA_DISPATCH(species_sum_stub, &snap::species_sum_cuda);

}  // namespace at::native
