/**********************************************************************/
/*                     DO NOT MODIFY THIS HEADER                      */
/*            Marlin, a Fourier spectral solver for MOOSE             */
/*                                                                    */
/*            Copyright 2024 Battelle Energy Alliance, LLC            */
/**********************************************************************/

#include "GrainOrientation.h"
#include "MarlinUtils.h"

#include "gtest/gtest.h"

#include <cmath>

namespace
{
const double pi = 3.14159265358979323846;

/// rotation by `angle` (degrees) about the z axis
std::vector<double>
rotZ(double angle)
{
  const double half = angle * pi / 360.0;
  return {std::cos(half), 0.0, 0.0, std::sin(half)};
}

double
angleBetween(const std::vector<double> & a, const std::vector<double> & b, bool cubic)
{
  const auto qa = torch::tensor(a, MooseTensor::floatTensorOptions()).view({1, 4});
  const auto qb = torch::tensor(b, MooseTensor::floatTensorOptions()).view({1, 4});
  return GrainOrientation::misorientationAngle(qa, qb, cubic).item<double>() * 180.0 / pi;
}
}

TEST(GrainOrientation, hashIsDeterministicAndUniform)
{
  EXPECT_EQ(GrainOrientation::uniformHash(1, 42, 0), GrainOrientation::uniformHash(1, 42, 0));
  EXPECT_NE(GrainOrientation::uniformHash(1, 42, 0), GrainOrientation::uniformHash(1, 43, 0));
  EXPECT_NE(GrainOrientation::uniformHash(1, 42, 0), GrainOrientation::uniformHash(2, 42, 0));
  EXPECT_NE(GrainOrientation::uniformHash(1, 42, 0), GrainOrientation::uniformHash(1, 42, 1));

  double sum = 0.0;
  const int n = 20000;
  for (int i = 0; i < n; ++i)
  {
    const auto u = GrainOrientation::uniformHash(7, i, 0);
    ASSERT_GE(u, 0.0);
    ASSERT_LT(u, 1.0);
    sum += u;
  }
  EXPECT_NEAR(sum / n, 0.5, 0.01);
}

TEST(GrainOrientation, randomQuaternionIsUnit)
{
  for (int id = 0; id < 100; ++id)
  {
    const auto q = GrainOrientation::randomQuaternion(3, id);
    EXPECT_NEAR(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3], 1.0, 1e-12);
  }
}

TEST(GrainOrientation, misorientationAngle)
{
  // without symmetry the angle is the rotation angle between the two
  EXPECT_NEAR(angleBetween(rotZ(10), rotZ(40), false), 30.0, 1e-3);
  EXPECT_NEAR(angleBetween(rotZ(0), rotZ(90), false), 90.0, 1e-3);
  // q and -q are the same rotation
  auto neg = rotZ(40);
  for (auto & v : neg)
    v = -v;
  EXPECT_NEAR(angleBetween(rotZ(10), neg, false), 30.0, 1e-3);

  // cubic symmetry: 90 degrees about a cube axis is the identity, 60 degrees
  // reduces to 30, 45 stays
  EXPECT_NEAR(angleBetween(rotZ(0), rotZ(90), true), 0.0, 0.05);
  EXPECT_NEAR(angleBetween(rotZ(0), rotZ(60), true), 30.0, 1e-3);
  EXPECT_NEAR(angleBetween(rotZ(0), rotZ(45), true), 45.0, 1e-3);
  // 180 degrees about [110] is a cubic symmetry operation
  const double s = std::sqrt(0.5);
  EXPECT_NEAR(angleBetween(rotZ(0), {0.0, s, s, 0.0}, true), 0.0, 0.05);

  // no grain on one side gives the background value
  const auto zero = torch::zeros({1, 4}, MooseTensor::floatTensorOptions());
  const auto q = torch::tensor(rotZ(30), MooseTensor::floatTensorOptions()).view({1, 4});
  EXPECT_NEAR(
      GrainOrientation::misorientationAngle(zero, q, false, -1.0).item<double>(), -1.0, 1e-12);
}
