# Solvers System

The child solvers of a [SolverSequence.md], one block per solver, run in the order of its
[!param](/TensorSolver/SolverSequence/solvers) every time step. Every child needs its own
`root_compute`.

!listing test/tests/coupling/sequence_scalar.i block=TensorSolver

!syntax list /TensorSolver/Solvers objects=True actions=False subsystems=False
