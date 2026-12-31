# TensorAveragePostprocessor

!syntax description /Postprocessors/TensorAveragePostprocessor

## Overview

Computes the average of the buffer selected with
[!param](/Postprocessors/TensorAveragePostprocessor/buffer): the sum over all entries divided by
the number of entries (`torch::sum` and `torch::numel`). Both run over each rank's owned cells (no
ghost layers) and are summed over the ranks. For a buffer with component axes, every component of
every cell counts as one entry, so the result is the average over the cells and the components.

## Example Input File Syntax

!listing test/tests/postprocessors/postprocessors.i block=Postprocessors/avg_c

!syntax parameters /Postprocessors/TensorAveragePostprocessor

!syntax inputs /Postprocessors/TensorAveragePostprocessor

!syntax children /Postprocessors/TensorAveragePostprocessor
