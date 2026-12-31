# ReciprocalIntegral

!syntax description /Postprocessors/ReciprocalIntegral

## Overview

This postprocessor acts on a reciprocal-space buffer $\hat u$, selected with
[!param](/Postprocessors/ReciprocalIntegral/buffer), and extracts its zero wave vector entry (the
constant contribution). It reports

!equation
\frac{V}{N}\, \mathrm{Re}\, \hat u(\vec k = 0),

where $N$ is the number of grid cells and $V$ the domain volume. For the forward transform of a
real-space field this is its integral, the result of the
[TensorIntegralPostprocessor](TensorIntegralPostprocessor.md) applied to that field.

The value is read from the entry at index zero of the rank's local buffer and is not communicated
between MPI ranks.

## Example Input File Syntax

!listing test/tests/postprocessors/postprocessors.i block=Postprocessors/int_c_bar

!syntax parameters /Postprocessors/ReciprocalIntegral

!syntax inputs /Postprocessors/ReciprocalIntegral

!syntax children /Postprocessors/ReciprocalIntegral
