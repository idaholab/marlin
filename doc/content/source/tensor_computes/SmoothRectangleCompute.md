# SmoothRectangleCompute

!syntax description /TensorComputes/Solve/SmoothRectangleCompute

## Overview

SmoothRectangleCompute interpolates a tensor value between the inside and the outside of a box.
The box is aligned with the x, y, z axes and spans from
([!param](/TensorComputes/Solve/SmoothRectangleCompute/x1),
[!param](/TensorComputes/Solve/SmoothRectangleCompute/y1),
[!param](/TensorComputes/Solve/SmoothRectangleCompute/z1)) to
([!param](/TensorComputes/Solve/SmoothRectangleCompute/x2),
[!param](/TensorComputes/Solve/SmoothRectangleCompute/y2),
[!param](/TensorComputes/Solve/SmoothRectangleCompute/z2)), with each lower coordinate less than
the upper one. The z coordinates are used in 3D only, the y coordinates in 2D and 3D. The output
is

!equation
u = h\, u_\text{inside} + (1 - h)\, u_\text{outside},

with $u_\text{inside}$ ([!param](/TensorComputes/Solve/SmoothRectangleCompute/inside)) and
$u_\text{outside}$ ([!param](/TensorComputes/Solve/SmoothRectangleCompute/outside)).

With [!param](/TensorComputes/Solve/SmoothRectangleCompute/int_width) $w = 0$ (the default) the
interface is sharp: $h = 1$ where $x_1 \le x \le x_2$ (and likewise for $y$ and $z$), and $0$
elsewhere. A sharp interface may cause numerical issues with the FFT solver. With $w > 0$, $h$ is
the product over the axes of a profile of the signed distance $d = \min(x - x_1, x_2 - x)$ to the
nearer face along that axis, chosen by
[!param](/TensorComputes/Solve/SmoothRectangleCompute/profile):

- `COS`: $h_x = \tfrac12 + \tfrac12 \sin(\pi d / w)$, with $d$ clamped to $[-w/2, w/2]$,
- `TANH`: $h_x = \tfrac12 + \tfrac12 \tanh(4 d / w)$.

The interface is centered on the faces of the box, where $h_x = \tfrac12$. `profile` has no
default and must be set when $w > 0$. A negative `int_width` is an error.

## Example Input File Syntax

!listing test/tests/tensor_compute/smooth_rectangle.i block=TensorComputes/Initialize

!syntax parameters /TensorComputes/Solve/SmoothRectangleCompute

!syntax inputs /TensorComputes/Solve/SmoothRectangleCompute

!syntax children /TensorComputes/Solve/SmoothRectangleCompute
