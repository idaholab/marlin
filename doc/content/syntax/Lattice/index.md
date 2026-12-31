# Lattice System

The `[Lattice]` block selects the lattice Boltzmann velocity set (also called a descriptor):
[LBMD2Q9.md] in 2D, [LBMD3Q19.md] or [LBMD3Q27.md] in 3D. A
[TensorProblem.md] holds at most one lattice. It defines the discrete velocities
$\mathbf{e}_i$, the weights $w_i$, the speed of sound $c_s^2 = 1/3$, the opposite directions,
the MRT transformation and relaxation matrices, and the incoming directions on every domain
face.

A lattice also provides the isotropic finite-difference stencils
$\partial_a \phi \approx \frac{1}{c_s^2}\sum_i w_i e_{i,a}\,\phi(\mathbf{x}+\mathbf{e}_i)$ and
$\nabla^2 \phi \approx \frac{2}{c_s^2}\sum_i w_i\,[\phi(\mathbf{x}+\mathbf{e}_i) - \phi(\mathbf{x})]$,
which `IsotropicGradient` and `IsotropicLaplacian` ([GradientOperator.md], [LaplacianOperator.md]) apply.

A lattice needs `parallel_mode = REAL_SPACE` in the [Domain](syntax/Domain/index.md), and gives
every buffer at least one ghost layer, in serial runs too.

## Example Input File Syntax

!listing test/tests/lbm/channel2D.i block=Lattice

!syntax list /Lattice objects=True actions=False subsystems=False

!syntax list /Lattice objects=False actions=False subsystems=True
