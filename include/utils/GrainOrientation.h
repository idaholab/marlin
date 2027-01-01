/**********************************************************************/
/*                     DO NOT MODIFY THIS HEADER                      */
/*            Marlin, a Fourier spectral solver for MOOSE             */
/*                                                                    */
/*            Copyright 2024 Battelle Energy Alliance, LLC            */
/*                        ALL RIGHTS RESERVED                         */
/**********************************************************************/

#pragma once

#include <torch/torch.h>
#include <array>
#include <cstdint>

/**
 * Helpers for per-grain property values. The random values are a pure function
 * of (seed, grain id, component): they need no stored generator state and are
 * identical on every rank, for every domain decomposition, and after a restart.
 */
namespace GrainOrientation
{

/// uniform value in [0, 1) from a counter based hash of (seed, id, component)
double uniformHash(uint64_t seed, int64_t id, unsigned int component);

/// uniformly distributed random rotation as a unit quaternion (w, x, y, z)
std::array<double, 4> randomQuaternion(uint64_t seed, int64_t id);

/**
 * Misorientation angle (radians) between two unit quaternion fields
 * ([..., 4], components w, x, y, z). With `cubic` the angle is reduced by the 24
 * proper rotations of the cubic point group (disorientation angle, at most
 * about 62.8 degrees). Where either quaternion is zero (no grain) the result
 * is `background`.
 */
torch::Tensor misorientationAngle(const torch::Tensor & qa,
                                  const torch::Tensor & qb,
                                  bool cubic,
                                  double background = 0.0);

} // namespace GrainOrientation
