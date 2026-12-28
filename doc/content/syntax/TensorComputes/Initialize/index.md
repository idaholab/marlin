# Initialize System

Tensor operators under this system are executed at the start of the simulation to set up initial values of
tensors. Dependency resolution is applied to automatically sort the execution order of dependent operators.

## Example Input File Syntax

A random initial concentration, the constant reciprocal-space factors of a Cahn-Hilliard solve,
and an initial chemical potential:

!listing examples/cahn_hilliard/cahnhilliard.i block=TensorComputes/Initialize

!syntax list /TensorComputes/Initialize objects=True actions=False subsystems=False

!syntax list /TensorComputes/Initialize objects=False actions=False subsystems=True

!syntax list /TensorComputes/Initialize objects=False actions=True subsystems=False
