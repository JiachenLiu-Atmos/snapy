#pragma once

// base
#include <configure.h>

namespace snap {

template <typename T>
void DISPATCH_MACRO coord_vec_raise_impl(T *v2, T *v3, T cth) {
  T v = (*v2);
  T w = (*v3);
  T sth2 = 1. - cth * cth;

  (*v2) = v / sth2 - w * cth / sth2;
  (*v3) = -v * cth / sth2 + w / sth2;
}

template <typename T>
void DISPATCH_MACRO coord_vec_lower_impl(T *v2, T *v3, T cth) {
  T v = (*v2);
  T w = (*v3);
  (*v2) = v + w * cth;
  (*v3) = w + v * cth;
}

// Two horizontal covariant force components for traditional Coriolis.
// The registered matrices map contravariant momentum to spherical momentum
// and spherical force back to covariant force. Only the two tangent rows
// enter the cross product. After the two outputs, the iterator carries
// density, three velocities, radial rotation rate, six forward matrix
// entries and four inverse matrix entries, in row-major order.
template <class Read>
inline DISPATCH_MACRO void cs_traditional_force(double &y, double &z,
                                                Read read) {
  float rho = read(2);
  float m0 = rho * read(3), m1 = rho * read(4), m2 = rho * read(5);
  float omega = 2.f * read(6);
  float m_theta = read(7) * m0 + read(8) * m1 + read(9) * m2;
  float m_phi = read(10) * m0 + read(11) * m1 + read(12) * m2;
  float f1 = omega * m_phi, f2 = -omega * m_theta;
  y = read(13) * f1 + read(14) * f2;
  z = read(15) * f1 + read(16) * f2;
}

// The separate ATen products in the face rotation round before addition.
// Keep that boundary on CPUs and on CUDA devices that contract multiply-add.
inline DISPATCH_MACRO double face_product(double a, double b) {
#ifdef __CUDA_ARCH__
  return __dmul_rn(a, b);
#else
  volatile double product = a * b;
  return product;
#endif
}

inline DISPATCH_MACRO void rotate_radial_components(float &y, float &z,
                                                    double cosine, double sine,
                                                    bool inverse) {
  if (inverse) {
    double tz = z / sine;
    double shear = face_product(tz, cosine);
    double ty = double(y) - shear;
    y = ty + shear;
    z = tz + face_product(ty, cosine);
  } else {
    y = double(y) + face_product(z, cosine);
    z = face_product(z, sine);
  }
}

// A triangular change of basis followed, for a flux, by lowering its index.
// Load both FP32 components before writing either, including for strided views.
inline DISPATCH_MACRO void rotate_face_components(
    float &normal, float &transverse, double normal_scale, double shear,
    double transverse_scale, double cosine, bool lower) {
  float n = normal_scale * normal;
  float t =
      face_product(shear, normal) + face_product(transverse_scale, transverse);
  normal = lower ? n + face_product(t, cosine) : n;
  transverse = lower ? t + face_product(n, cosine) : t;
}

}  // namespace snap
