/**********************************************************************/
/*                     DO NOT MODIFY THIS HEADER                      */
/*            Marlin, a Fourier spectral solver for MOOSE             */
/*                                                                    */
/*            Copyright 2024 Battelle Energy Alliance, LLC            */
/*                        ALL RIGHTS RESERVED                         */
/**********************************************************************/

#include "GrainOrientation.h"

#include "MooseError.h"

#include <cmath>

namespace GrainOrientation
{

namespace
{

/// splitmix64 finalizer
uint64_t
mix(uint64_t z)
{
  z += 0x9e3779b97f4a7c15ULL;
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
  return z ^ (z >> 31);
}

} // namespace

double
uniformHash(uint64_t seed, int64_t id, unsigned int component)
{
  const uint64_t h = mix(mix(mix(seed) ^ static_cast<uint64_t>(id)) ^ component);
  // 53 random bits
  return static_cast<double>(h >> 11) * (1.0 / 9007199254740992.0);
}

std::array<double, 4>
randomQuaternion(uint64_t seed, int64_t id)
{
  // Shoemake's method for uniformly distributed rotations
  const double two_pi = 6.283185307179586476925286766559;
  const double u1 = uniformHash(seed, id, 0);
  const double u2 = uniformHash(seed, id, 1);
  const double u3 = uniformHash(seed, id, 2);
  const double a = std::sqrt(1.0 - u1);
  const double b = std::sqrt(u1);
  return {{b * std::cos(two_pi * u3),
           a * std::sin(two_pi * u2),
           a * std::cos(two_pi * u2),
           b * std::sin(two_pi * u3)}};
}

torch::Tensor
misorientationAngle(const torch::Tensor & qa,
                    const torch::Tensor & qb,
                    bool cubic,
                    double background)
{
  if (qa.dim() < 1 || qa.size(-1) != 4 || !qa.sizes().equals(qb.sizes()))
    mooseError("Quaternion fields must have identical shapes with a trailing dimension of 4.");

  const auto aw = qa.select(-1, 0), ax = qa.select(-1, 1), ay = qa.select(-1, 2),
             az = qa.select(-1, 3);
  const auto bw = qb.select(-1, 0), bx = qb.select(-1, 1), by = qb.select(-1, 2),
             bz = qb.select(-1, 3);

  // relative rotation conj(qa) * qb
  const auto w = aw * bw + ax * bx + ay * by + az * bz;
  const auto x = aw * bx - ax * bw - ay * bz + az * by;
  const auto y = aw * by + ax * bz - ay * bw - az * bx;
  const auto z = aw * bz - ax * by + ay * bx - az * bw;

  torch::Tensor cos_half;
  if (cubic)
  {
    // the largest scalar part over the 24 cubic symmetry operators follows
    // from the sorted magnitudes a >= b >= c >= d of the components
    const auto sorted =
        std::get<0>(torch::stack({w, x, y, z}, -1).abs().sort(-1, /*descending=*/true));
    const auto a = sorted.select(-1, 0);
    const auto b = sorted.select(-1, 1);
    cos_half = torch::maximum(torch::maximum(a, (a + b) / std::sqrt(2.0)), sorted.sum(-1) / 2.0);
  }
  else
    cos_half = w.abs();

  const auto angle = 2.0 * torch::acos(cos_half.clamp(0.0, 1.0));
  const auto valid = (qa.abs().sum(-1) > 0) & (qb.abs().sum(-1) > 0);
  return torch::where(valid, angle, torch::full_like(angle, background));
}

} // namespace GrainOrientation
