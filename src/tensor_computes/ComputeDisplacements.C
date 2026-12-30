/**********************************************************************/
/*                     DO NOT MODIFY THIS HEADER                      */
/*            Marlin, a Fourier spectral solver for MOOSE             */
/*                                                                    */
/*            Copyright 2024 Battelle Energy Alliance, LLC            */
/*                        ALL RIGHTS RESERVED                         */
/**********************************************************************/

#include "ComputeDisplacements.h"
#include "MooseError.h"
#include "DomainAction.h"
#include "MarlinUtils.h"
#include "GradientOperator.h"
#include "FFTMechanics.h"
#include "TensorProblem.h"

registerMooseObject("MarlinApp", ComputeDisplacements);

InputParameters
ComputeDisplacements::validParams()
{
  InputParameters params = TensorOperator<>::validParams();
  params.addClassDescription(
      "Compute nodal displacements from the cell centered deformation gradient tensor.");
  params.addRequiredParam<TensorInputBufferName>("F", "Deformation gradient tensor.");
  params.addParam<MooseEnum>(
      "gradient_operator",
      GradientOperator::options(),
      "Discrete gradient the deformation gradient was computed with. Must match the "
      "`gradient_operator` of the mechanics solve.");
  return params;
}

ComputeDisplacements::ComputeDisplacements(const InputParameters & parameters)
  : TensorOperator<>(parameters),
    _deformation_gradient_tensor(getInputBuffer("F")),
    _gradient_operator(getParam<MooseEnum>("gradient_operator"))
{
  // The displacements are integrated in Fourier space. (This is checked here rather than in
  // check(), as the reciprocal space grid used below does not exist in that mode.)
  if (_domain.isRealSpaceMode())
    mooseError("Nodal displacements are not available with the REAL_SPACE parallel mode, which "
               "does not provide Fourier transforms.");

  const auto q = GradientOperator::waveVector(_domain, _gradient_operator);
  const auto q2 = torch::sum(q * q, -1, true);
  const auto zero = q2 == 0;
  _q_over_q2 = torch::where(zero, torch::zeros_like(q), q / torch::where(zero, 1.0, q2))
                   .to(MooseTensor::complexFloatTensorOptions());
  _factor = (GradientOperator::centerToNodePhase(_domain) * (-_imaginary)).unsqueeze(-1);

  // On a decomposed domain the upper node layer of a rank along a decomposed axis is the first
  // layer of the neighboring rank. A shift by one cell along axis d is the phase exp(i k_d h_d) in
  // Fourier space, so that layer is the last local layer of the shifted field, which takes one
  // additional inverse transform per non-empty subset of the decomposed axes.
  const auto decomposed = _domain.getDecomposedAxes();
  for (const auto d : make_range(_dim))
    if (decomposed[d])
      _decomposed_axes.push_back(d);

  const auto & h = _domain.getGridSpacing();
  _shift_phase.resize(std::size_t(1) << _decomposed_axes.size());
  for (std::size_t mask = 1; mask < _shift_phase.size(); ++mask)
  {
    // the reciprocal axes are aligned with their dimension, so the sum broadcasts
    auto phi = torch::zeros({}, _domain.getReciprocalAxis(0).options());
    for (const auto b : index_range(_decomposed_axes))
      if (mask & (std::size_t(1) << b))
      {
        const auto d = _decomposed_axes[b];
        phi = phi + _domain.getReciprocalAxis(d) * h(d);
      }
    _shift_phase[mask] = torch::polar(torch::ones_like(phi), phi).unsqueeze(-1);
  }
}

void
ComputeDisplacements::check()
{
  // integrating F with a gradient operator other than the one it was computed with does not
  // reproduce F
  // Only the mechanics solves that update this deformation gradient are compared, i.e. those that
  // read it as their old state or write it directly.
  const auto & F_name = getParam<TensorInputBufferName>("F");
  for (const auto & compute : _tensor_problem.getComputes())
    if (const auto mech = dynamic_cast<FFTMechanics *>(compute.get()))
      if ((mech->getParam<TensorInputBufferName>("F") == F_name ||
           mech->getSuppliedItems().count(F_name)) &&
          !mech->gradientOperator().compareCurrent(_gradient_operator))
        paramError("gradient_operator",
                   "does not match the gradient operator '",
                   std::string(mech->gradientOperator()),
                   "' of the mechanics solve '",
                   mech->name(),
                   "'.");
}

void
ComputeDisplacements::computeBuffer()
{
  const auto & F = _deformation_gradient_tensor;
  if (!F.defined())
    return;

  mooseAssert(
      F.size(-1) == _dim && F.size(-2) == _dim,
      "Value dimensions of the deformation gradient tensor to not match the problem dimension");

  // split into the affine part and the periodic fluctuation gradient H = grad u~
  const auto Fbox = _domain.average(F);
  const auto Hbar = _domain.fft(F - Fbox);

  // Integrate the fluctuation, H_ij = D_j u~_i, where D is the discrete gradient that maps nodal
  // displacements to cell center gradients. Its symbol is i q exp(i k.h/2), so
  // u~_i = -i exp(-i k.h/2) H_ij q_j / q^2 are the displacements at the cell corners (nodes).
  const auto ubar = _factor * torch::einsum("...ij,...j->...i", {Hbar, _q_over_q2});

  // fields[mask] is the fluctuation shifted by one cell along the decomposed axes in mask. Only
  // the unshifted field exists on a domain that is not decomposed.
  std::vector<torch::Tensor> fields(std::size_t(1) << _decomposed_axes.size());
  fields[0] = _domain.ifft(ubar);
  for (std::size_t mask = 1; mask < fields.size(); ++mask)
    fields[mask] = _domain.ifft(_shift_phase[mask] * ubar);

  // Periodic wrap onto the oversized nodal grid (n+1 nodes per direction). A rank owns the full
  // extent of the axes that are not decomposed, where the upper node layer is its own first layer.
  const auto decomposed = _domain.getDecomposedAxes();
  for (const auto d : make_range(_dim))
    if (!decomposed[d])
      for (auto & field : fields)
        field = torch::cat({field, field.narrow(d, 0, 1)}, d);

  // Along a decomposed axis the upper node layer is the first layer of the (periodic) neighbor,
  // which is the last local layer of the field shifted along that axis. Edges and corners shared
  // by several decomposed axes come from the fields that are shifted along all of them.
  for (const auto b : index_range(_decomposed_axes))
  {
    const auto d = _decomposed_axes[b];
    const auto bit = std::size_t(1) << b;
    for (std::size_t mask = 0; mask < fields.size(); ++mask)
      if (!(mask & bit))
        fields[mask] = torch::cat({fields[mask], fields[mask | bit].narrow(d, -1, 1)}, d);
  }
  auto u = fields[0];

  // affine part at the node positions
  const auto H0 = Fbox - torch::eye(_dim, F.options());
  const auto & h = _domain.getGridSpacing();
  for (const auto d : make_range(_dim))
  {
    // node coordinates: lower corner of every cell plus the upper corner of the last cell
    const auto centers = _domain.getAxis(d).reshape({-1});
    const auto nodes = torch::cat({centers - h(d) / 2.0, centers.narrow(0, -1, 1) + h(d) / 2.0});
    std::vector<int64_t> shape(_dim + 1, 1);
    shape[d] = nodes.size(0);
    u = u + nodes.reshape(shape) * H0.select(-1, d);
  }

  _u = u;
}
