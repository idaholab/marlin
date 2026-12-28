# ParsedCompute

!syntax description /TensorComputes/Solve/ParsedCompute

## Overview

Evaluates a user\-provided algebraic expression to compute the target buffer from named inputs and
coordinates. Specify the expression via
[!param](/TensorComputes/Solve/ParsedCompute/expression) (FParser syntax) and list input buffers with
[!param](/TensorComputes/Solve/ParsedCompute/inputs), which the expression uses by name. The
expression is evaluated entry by entry and compiled once, at construction.

- [!param](/TensorComputes/Solve/ParsedCompute/constant_names) and
  [!param](/TensorComputes/Solve/ParsedCompute/constant_expressions) define named constants; each
  constant expression may use the constants listed before it.
- [!param](/TensorComputes/Solve/ParsedCompute/extra_symbols) adds the symbols `i` (imaginary
  unit), `x`, `y`, `z` (real space cell-center coordinates), `kx`, `ky`, `kz` (reciprocal space
  wavenumbers), `k2` (the square of the wave vector), `t` (the substep time), `pi` and `e`. These
  names cannot then be used for inputs or constants.
- [!param](/TensorComputes/Solve/ParsedCompute/derivatives) replaces the expression by its
  derivative with respect to the listed inputs (one after the other, for several entries); each
  must be listed in `inputs`.
- [!param](/TensorComputes/Solve/ParsedCompute/is_integer) turns the result into an integer
  tensor. Otherwise a real result of another type (a single precision tensor from an `if()` with
  constant branches, or a boolean one from a comparison) is converted to the floating point type.

An expression that does not depend on an axis (e.g. a function of `x` only) gives a tensor of size
1 along that axis. Outside `REAL_SPACE` mode,
[!param](/TensorComputes/Solve/ParsedCompute/expand) `= REAL` or `RECIPROCAL` expands it to the
real or reciprocal grid's shape; by default it is stored as is. In `REAL_SPACE` mode `expand` is
not used: the result is always expanded to the buffer's shape, ghost layers included, and an
expression that depends on no buffer and no coordinate is an error (use [ConstantTensor.md]).

The compute is not JIT traced.

## Example Input File Syntax

!listing test/tests/gradient/gradient_square.i block=TensorComputes/Initialize

The derivative of a free energy with respect to the order parameter `eta1`:

!listing test/tests/implicit_fd/bicrystal.i block=TensorComputes/Solve/dF1_compute

!syntax parameters /TensorComputes/Solve/ParsedCompute

!syntax inputs /TensorComputes/Solve/ParsedCompute

!syntax children /TensorComputes/Solve/ParsedCompute
