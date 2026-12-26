# DominantOrderParameter

!syntax description /TensorComputes/Solve/DominantOrderParameter

## Overview

Writes the index $\operatorname{argmax}_i \eta_i$ of the largest order parameter in each cell as an
integer field ([!param](/TensorComputes/Solve/DominantOrderParameter/index_type)). The index
counts the entries of [!param](/TensorComputes/Solve/DominantOrderParameter/op_buffers) from zero.
If a [!param](/TensorComputes/Solve/DominantOrderParameter/threshold) is given, cells where no
order parameter exceeds it get the index -1.

The field is meant for output. Together with the grain id buffer of the `GrainTracker` (see
its `grain_id_buffer_type` parameter) and [GrainBoundaryOverlap.md] it visualizes a polycrystal
with three scalar fields instead of one field per order parameter. Set
[!param](/TensorComputes/Solve/DominantOrderParameter/grain_tracker) to compute the index after
the tracker has remapped grains, so that it is consistent with the grain ids.

## Example Input File Syntax

!listing test/tests/grain_tracker/grain_output_fields.i block=TensorComputes/Postprocess/dominant_op

!syntax parameters /TensorComputes/Solve/DominantOrderParameter

!syntax inputs /TensorComputes/Solve/DominantOrderParameter

!syntax children /TensorComputes/Solve/DominantOrderParameter
