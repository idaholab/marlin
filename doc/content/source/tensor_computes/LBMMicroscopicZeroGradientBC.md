# LBMMicroscopicZeroGradientBC

!syntax description /TensorComputes/BCs/LBMMicroscopicZeroGradientBC

## Overview

Imposes a zero normal gradient on the microscopic distributions at a domain face, e.g. at an
outflow: after streaming, every population of the face cells is copied from the cell one layer
inside the domain,

!equation
f_i(\mathbf{x}_b) = f_i(\mathbf{x}_b - \mathbf{n}),

with $\mathbf{n}$ the outward normal of the face. Choose the face via
[!param](/TensorComputes/BCs/LBMMicroscopicZeroGradientBC/boundary) and provide the distribution via
[!param](/TensorComputes/BCs/LBMMicroscopicZeroGradientBC/buffer). Only the domain faces are
supported: `wall` and `region` set nothing.

## Example Input File Syntax

!listing test/tests/lbm/obstacle.i block=TensorComputes/BCs/right

!syntax parameters /TensorComputes/BCs/LBMMicroscopicZeroGradientBC

!syntax inputs /TensorComputes/BCs/LBMMicroscopicZeroGradientBC

!syntax children /TensorComputes/BCs/LBMMicroscopicZeroGradientBC
