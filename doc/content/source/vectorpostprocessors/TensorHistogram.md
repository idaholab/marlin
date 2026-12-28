# TensorHistogram

!syntax description /VectorPostprocessors/TensorHistogram

This VectorPostprocessor will compute a histogram of the provided tensor with user defined lower and upper bounds and a given number of bins.
Two columns will be generated. `bin` contains the center value of the histogram bin corresponding to the vector row, and `count` contains the
number of cells with a value that falls into the histogram bin.

## Overview

The range from [!param](/VectorPostprocessors/TensorHistogram/min) to
[!param](/VectorPostprocessors/TensorHistogram/max) is split into
[!param](/VectorPostprocessors/TensorHistogram/bins) bins of equal width (computed with
`at::native::histogramdd`). Values outside the range are not counted. Every entry of the buffer
counts, so a buffer with component axes contributes one value per component and cell. A `min`
larger than `max` is an error.

The histogram is computed from the rank's whole local buffer, including any ghost layers (every
buffer of a lattice Boltzmann problem carries one ghost layer), and the counts are not summed over
the MPI ranks.

## Example Input File Syntax

!listing test/tests/histogram/test.i block=VectorPostprocessors/hist

!syntax parameters /VectorPostprocessors/TensorHistogram

!syntax inputs /VectorPostprocessors/TensorHistogram

!syntax children /VectorPostprocessors/TensorHistogram
