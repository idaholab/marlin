/**********************************************************************/
/*                     DO NOT MODIFY THIS HEADER                      */
/*            Marlin, a Fourier spectral solver for MOOSE             */
/*                                                                    */
/*            Copyright 2024 Battelle Energy Alliance, LLC            */
/*                        ALL RIGHTS RESERVED                         */
/**********************************************************************/

#include "ETDRK4Solver.h"
#include "gtest/gtest.h"

#include <array>
#include <vector>

// The ETDRK4 weights for h = 1 against 60-digit evaluations of the Cox-Matthews closed forms,
// across the series / closed form switch at |z| = 1 and down to z = 0, where the closed forms
// lose every digit.
TEST(ETDRK4CoefficientsTest, MatchCoxMatthews)
{
  // z, f1, f2, f3, q
  const std::vector<std::array<double, 5>> reference = {
      {0, 0.16666666666666666, 0.16666666666666666, 0.16666666666666666, 0.5},
      {1e-12, 0.16666666666683333, 0.16666666666675001, 0.16666666666666666, 0.50000000000012501},
      {-1e-6, 0.16666650000007499, 0.16666658333335832, 0.16666666666665833, 0.49999987500002085},
      {-1e-3, 0.16650007497778274, 0.16658335832777876, 0.16666665833611052, 0.49987502083072943},
      {-0.5, 0.099589653218862512, 0.13061319425266849, 0.16489625034519675, 0.44239843385719024},
      {-0.999, 0.057031756597815744, 0.1036850104162777, 0.16061308200367716, 0.39355955868722736},
      {-1, 0.056964470628461425, 0.10363832351432696, 0.16060279414278839, 0.39346934028736658},
      {-1.001, 0.056897246402817618, 0.10359166270499458, 0.1605925007705172, 0.39337915066286205},
      {0.75, 0.34503712809910558, 0.24592587670318616, 0.16059272057171597, 0.60665521949093515},
      {-3, -0.0035302038552965462, 0.0462568645125674, 0.13524038968240565, 0.25895661328385672},
      {-40, -0.00056250000000000007, 0.00059374999999999999, 0.0231875, 0.024999999948471161},
  };

  std::vector<double> z;
  for (const auto & row : reference)
    z.push_back(row[0]);
  const auto L = torch::tensor(z, torch::kFloat64);
  const auto c = ETDRK4Solver::coefficients(L, 1.0);
  const auto expected_exp = torch::exp(L);
  const auto expected_exp_half = torch::exp(L / 2.0);

  for (const auto i : index_range(reference))
  {
    const auto & [zi, f1, f2, f3, q] = reference[i];
    const auto close = [](double actual, double expected)
    { return std::abs(actual - expected) <= 4e-15 * std::abs(expected); };
    EXPECT_TRUE(close(c.f1[i].item<double>(), f1)) << "f1 at z = " << zi;
    EXPECT_TRUE(close(c.f2[i].item<double>(), f2)) << "f2 at z = " << zi;
    EXPECT_TRUE(close(c.f3[i].item<double>(), f3)) << "f3 at z = " << zi;
    EXPECT_TRUE(close(c.q[i].item<double>(), q)) << "q at z = " << zi;
    EXPECT_EQ(c.exp[i].item<double>(), expected_exp[i].item<double>());
    EXPECT_EQ(c.exp_half[i].item<double>(), expected_exp_half[i].item<double>());
  }
}

// The weights scale with h at fixed z = L h.
TEST(ETDRK4CoefficientsTest, ScaleWithStep)
{
  const auto L = torch::tensor(std::vector<double>{-0.25, -4.0}, torch::kFloat64);
  const auto c1 = ETDRK4Solver::coefficients(L * 0.5, 2.0);
  const auto c2 = ETDRK4Solver::coefficients(L, 1.0);
  for (const auto & [a, b] : std::vector<std::pair<torch::Tensor, torch::Tensor>>{
           {c1.f1, c2.f1}, {c1.f2, c2.f2}, {c1.f3, c2.f3}, {c1.q, c2.q}})
    EXPECT_TRUE(torch::allclose(a, 2.0 * b, 1e-14, 0.0));
}
