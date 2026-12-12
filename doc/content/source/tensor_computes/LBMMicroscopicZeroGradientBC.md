# LBMMicroscopicZeroGradientBC

!syntax description /TensorComputes/BCs/LBMMicroscopicZeroGradientBC

This object implements zero flux Neumann BC on LBM distribution functions.

## Overview

Imposes zero normal gradient on the microscopic distributions at selected domain faces. Choose
faces via [!param](/TensorComputes/BCs/LBMMicroscopicZeroGradientBC/boundary) and provide the
target distribution via [!param](/TensorComputes/BCs/LBMMicroscopicZeroGradientBC/buffer).

## Example Input File Syntax

!listing test/tests/lbm/obstacle.i block=TensorComputes/BCs/right

!syntax parameters /TensorComputes/BCs/LBMMicroscopicZeroGradientBC

!syntax inputs /TensorComputes/BCs/LBMMicroscopicZeroGradientBC

!syntax children /TensorComputes/BCs/LBMMicroscopicZeroGradientBC
