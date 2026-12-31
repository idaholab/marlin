# Example Problems

The input files under `examples/` in the Marlin repository, grouped by solver. Some lattice
Boltzmann examples read their geometry or initial fields from HDF5 files (a buffer's
[!param](/TensorBuffers/PlainTensorBuffer/file)), which the notebook next to the input writes.

## Fourier spectral solvers

### Cahn-Hilliard

\begin{equation}
\frac{\partial c}{\partial t} = \nabla\cdot\left(M\nabla\mu\right), \quad
\mu = \frac{\partial f}{\partial c} - \kappa\nabla^2 c
\end{equation}

\begin{equation}
\frac{\partial \bar c}{\partial t}= -M{\vec k}^2\bar\mu_f-M\kappa{\vec k}^4\bar c
\end{equation}

with $\bar\mu_f$ the Fourier transform of $\partial f/\partial c$, integrated with
[AdamsBashforthMoulton.md].

- `examples/cahn_hilliard/cahnhilliard.i`: a 2D solve on a mesh with one element per grid cell,
  with the buffers mapped onto AuxVariables for Exodus output.
- `examples/cahn_hilliard/cahnhilliard2.i`: the same solve on a 3D grid, with [XDMFTensorOutput.md].
- `examples/cahn_hilliard/cahnhilliard3.i`, `examples/cahn_hilliard/cahnhilliard4.i`: 3D solves on a
  smaller grid, the latter with a free energy that varies along $x$.
- `examples/cahn_hilliard/cahnhilliard_fem.i`: a 3D Cahn-Hilliard problem solved with the finite
  element MOOSE phase field module, for comparison.

### Swift-Hohenberg

\begin{equation}
\frac{\partial \psi}{\partial t} = \left(r-a^2(1+\nabla^2)^2 \right)\psi+N(\psi)
\end{equation}

with $N(\psi)=0.2\psi^2-\psi^3$.

- `examples/swift_hohenberg/swifthohenberg.i`: a random melt that crystallizes.
- `examples/swift_hohenberg/rotating_grain.i`: a circular grain rotated against the surrounding
  matrix, with a low-pass filter of the order parameter in `[TensorComputes/Postprocess]`.

### Other models

- `examples/phase_field_crystal/pfc_fcc_atomic_structure.i`,
  `examples/phase_field_crystal/pfc_fcc_atomic_structure_3d.i`: the two-mode FCC phase field
  crystal model in 2D and 3D.
- `examples/anisotropic_grain_growth/five_grains_2D.i`: five grains with anisotropic grain
  boundary energies; `isotropic_five_grain.i` is its isotropic reference, and
  `spherical_grain_Ni.i` a spherical grain in 3D with the anisotropic grain boundary energy of
  nickel.
- `examples/libtorch_kks/KKS_libtorch.i`: a Kim-Kim-Suzuki model with the Gibbs energy supplied
  by a torch model, which `generate_torch_model.py` writes.
- `examples/degeus_mechanics/mech.i`: finite strain mechanics of a two-phase microstructure with
  [FFTMechanics.md].

## Implicit finite differences

- `examples/implicit_kks/KKS_no_flux_implicit.i`: a Kim-Kim-Suzuki model with no-flux faces,
  solved with [ImplicitFDSolver.md] and an adaptive time step.

## Lattice Boltzmann

Flows solved with [LBMSolver.md]:

- `examples/lbm/Hagen–Poiseuille/channel.i`: a body-force driven channel flow.
- `examples/lbm/Karman-vortex/cylinder.i`: the vortex street behind a cylinder.
- `examples/lbm/Formula1-aerodynamics/f1.i`: the 3D flow around a car.
- `examples/lbm/Pebbles/pebbles.i`: the flow and temperature in a pebble bed.
- `examples/lbm/natural_convection_3D/convection.i`: natural convection in a 3D geometry with a
  heat source, from a temperature distribution and a buoyancy force.
- `examples/lbm/Rayleigh-Benard/rayleigh-benard.i`: Rayleigh-Benard convection in 2D, which
  includes `buffers.i`, `solve.i` and `boundary.i`.
- `examples/lbm/rarefied_gas/channel.i`: a rarefied gas flow through a porous geometry, with a
  relaxation time from the local Knudsen number and specular reflection on the walls.
- `examples/lbm/Phase-field/`: two-phase flows with the phase field lattice Boltzmann model of
  Physical Review E 97, 033309 (2018): `static_bubble.i` (and
  `static_bubble_3d.i`), `layered_poiseuille.i`, `spinodal_decomposition.i` and
  `droplet_impact.i`.

## Coupled lattice Boltzmann and finite differences

A lattice Boltzmann flow and a finite-difference temperature in one time step, with
[SolverSequence.md]:

- `examples/coupled_fd_lbm/conjugate_heat/counterflow.i`: conjugate heat transfer between two
  counter-flowing streams split by a conducting wall.
- `examples/coupled_fd_lbm/rayleigh_benard/rayleigh_benard_1e14.i`: turbulent Rayleigh-Benard
  convection at $Ra = 10^{14}$ and $Pr = 1$.

## Finite element

- `examples/impact/`: impact problems that use the MOOSE contact and solid mechanics modules
  only, no Marlin objects.
