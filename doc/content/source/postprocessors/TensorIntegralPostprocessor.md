# TensorIntegralPostprocessor

!syntax description /Postprocessors/TensorIntegralPostprocessor

## Overview

Integrates the buffer $u$ selected with
[!param](/Postprocessors/TensorIntegralPostprocessor/buffer) over the domain. It computes the
average of [TensorAveragePostprocessor.md] and multiplies it by the domain volume $V$ (the product
of the domain extents):

!equation
\int u \, dV \approx \frac{V}{N} \sum_{\text{cells}} u = \Delta V \sum_{\text{cells}} u,

with $N$ the number of grid cells and $\Delta V$ the cell volume. The sum runs over each rank's
owned cells (no ghost layers) and over the ranks. For a buffer with component axes the average
runs over the components too, so the result is the integral of the mean component.

## Example Input File Syntax

!listing test/tests/postprocessors/postprocessors.i block=Postprocessors/int_c

!syntax parameters /Postprocessors/TensorIntegralPostprocessor

!syntax inputs /Postprocessors/TensorIntegralPostprocessor

!syntax children /Postprocessors/TensorIntegralPostprocessor
