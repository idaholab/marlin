# ParsedCompute

!syntax description /TensorComputes/Solve/ParsedCompute

## Overview

Evaluates a user\-provided algebraic expression to compute the target buffer from named inputs and
coordinates. Specify the expression via
[!param](/TensorComputes/Solve/ParsedCompute/expression) and list input buffers with
[!param](/TensorComputes/Solve/ParsedCompute/inputs). Enabling
[!param](/TensorComputes/Solve/ParsedCompute/extra_symbols) adds symbols like `x`, `y`, `z`.

## Result shape

The result always has the full cell shape of its space; only the leading (cell) dimensions
are expanded, and trailing value dimensions (e.g. of a vector or rank two tensor input) are
kept.

- In `REAL_SPACE` parallel mode the result has the ghost padded real space shape.
- In the spectral modes the space is set with
  [!param](/TensorComputes/Solve/ParsedCompute/expand) (`REAL` or `RECIPROCAL`). With
  [!param](/TensorComputes/Solve/ParsedCompute/inputs) it may be omitted and is inferred from
  the cell dimensions of the inputs, which must all live in the same space. Without inputs (a
  constant or an expression of `x`, `y`, `z`, `t` only) it is required.

## Example Input File Syntax

!listing test/tests/gradient/gradient_square.i block=TensorComputes/Initialize/diff

!syntax parameters /TensorComputes/Solve/ParsedCompute

!syntax inputs /TensorComputes/Solve/ParsedCompute

!syntax children /TensorComputes/Solve/ParsedCompute
