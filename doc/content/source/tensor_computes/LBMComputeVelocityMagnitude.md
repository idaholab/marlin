# LBMComputeVelocityMagnitude

!syntax description /TensorComputes/Solve/LBMComputeVelocityMagnitude

## Overview

Computes the Euclidean magnitude (the speed) of a velocity vector field, over its first `dim`
components, and stores it into the output buffer. Select the destination via
[!param](/TensorComputes/Solve/LBMComputeVelocityMagnitude/buffer) and supply the vector field with
[!param](/TensorComputes/Solve/LBMComputeVelocityMagnitude/velocity). The speed is a common
[!param](/TensorSolver/LBMSolver/steady_state_buffer) of the [LBMSolver.md].

## Example Input File Syntax

!listing test/tests/lbm/obstacle.i block=TensorComputes/Solve/Speed

!syntax parameters /TensorComputes/Solve/LBMComputeVelocityMagnitude

!syntax inputs /TensorComputes/Solve/LBMComputeVelocityMagnitude

!syntax children /TensorComputes/Solve/LBMComputeVelocityMagnitude
