/**********************************************************************/
/*                     DO NOT MODIFY THIS HEADER                      */
/*            Marlin, a Fourier spectral solver for MOOSE             */
/*                                                                    */
/*            Copyright 2024 Battelle Energy Alliance, LLC            */
/*                        ALL RIGHTS RESERVED                         */
/**********************************************************************/
#pragma once

#include "TensorOperator.h"
#include "LinearFDOperator.h"
#include "StencilKernel.h"
#include "Discretization.h"

/**
 * factor * Laplacian(Laplacian(u)), discretized by the template parameter: CentralBiharmonic
 * (the central Laplacian composed with itself, the 13-point stencil in 2D for the 3-point
 * Laplacian), IsotropicBiharmonic (the [Lattice]'s isotropic Laplacian composed with itself) and
 * SpectralBiharmonic (k^4 in Fourier space).
 */
template <Discretization discretization>
class BiharmonicOperatorTempl : public TensorOperator<torch::Tensor>, public LinearFDOperator
{
public:
  static InputParameters validParams();

  BiharmonicOperatorTempl(const InputParameters & parameters);

  virtual void realSpaceComputeBuffer() override;

  virtual void computeBuffer() override;

  virtual void gridChanged() override;

  /// factor * the Laplacian stencil composed with itself (one entry per offset)
  virtual Stencil stencilAt() const override;
  virtual Stencil stencilAt(const std::vector<Real> & grid_spacing) const override;
  virtual Definiteness definiteness() const override;
  virtual const std::string & inputBufferName() const override { return _input_name; }

  /// the face pairs of the Laplacian applied twice; none for the 5-point central Laplacian
  virtual FaceClosure faceClosure() const override;

protected:
  /// set _w_reflection and _two_stage from the boundary conditions of the input buffer
  void setFaceReflections();
  /// the domain's grid spacing per axis
  std::vector<Real> gridSpacing() const;
  /// the Laplacian that is composed (unit factor)
  Stencil laplacianStencil(const std::vector<Real> & grid_spacing) const;
  /// the Laplacian of t on its interior (one cell less on each side of every axis)
  torch::Tensor interiorLaplacian(const torch::Tensor & t) const;

  /// stencil radius of the underlying Laplacian
  const unsigned int _laplacian_radius;
  /// input buffer name
  const TensorInputBufferName _input_name;
  /// input buffer
  const torch::Tensor & _u_in;
  /// prefactor
  const Real _factor;
  /// the composed stencil at the domain's grid spacing, applied matrix-free
  StencilKernel _kernel;
  /// the isotropic Laplacian that is composed, applied twice next to the faces with reflections
  /// of w
  StencilKernel _laplacian_kernel;
  /// per face, the sign of the reflection that sets the ghosts of w = Laplacian(u) on this rank's
  /// domain faces: -1 for a Dirichlet face (Laplacian(u) = 0), +1 for a Neumann face
  /// (dLaplacian(u)/dn = 0), 0 for none (periodic, a neighboring rank, or another condition)
  std::vector<int> _w_reflection;
  /// apply the Laplacian twice with the w ghosts above (a Laplacian that reads one cell, with
  /// such faces only)
  bool _two_stage;
};

typedef BiharmonicOperatorTempl<Discretization::CENTRAL> CentralBiharmonic;
typedef BiharmonicOperatorTempl<Discretization::ISOTROPIC> IsotropicBiharmonic;
typedef BiharmonicOperatorTempl<Discretization::SPECTRAL> SpectralBiharmonic;
