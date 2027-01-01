# GrainMisorientation

!syntax description /TensorComputes/Solve/GrainMisorientation

## Overview

Computes the misorientation angle between two fields of unit quaternions $(w, x, y, z)$ stored in a
trailing tensor dimension, typically two of the per-order-parameter orientation buffers written by
[GrainProperty.md]. The relative rotation is $\Delta q = q_a^{*} q_b$ and the angle is
$\theta = 2 \arccos |\Delta q_w|$.

With [!param](/TensorComputes/Solve/GrainMisorientation/symmetry) `= cubic` the angle is minimized
over the 24 proper rotations of the cubic point group (the disorientation angle). With the sorted
magnitudes $a \ge b \ge c \ge d$ of the components of $\Delta q$ this is

\begin{equation}
\cos\frac{\theta}{2} = \max\left(a,\ \frac{a+b}{\sqrt 2},\ \frac{a+b+c+d}{2}\right).
\end{equation}

Where either quaternion is zero (no grain on that order parameter near the cell) the result is
[!param](/TensorComputes/Solve/GrainMisorientation/background_value). The resulting scalar field
can be used in parsed expressions, e.g. for a misorientation dependent grain boundary energy.

## Example Input File Syntax

!listing test/tests/grain_tracker/grain_tracker_properties.i block=TensorComputes/Postprocess/mis01

!syntax parameters /TensorComputes/Solve/GrainMisorientation

!syntax inputs /TensorComputes/Solve/GrainMisorientation

!syntax children /TensorComputes/Solve/GrainMisorientation
