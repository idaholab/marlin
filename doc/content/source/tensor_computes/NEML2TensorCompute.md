# NEML2TensorCompute

!syntax description /TensorComputes/Solve/NEML2TensorCompute

Use a NEML2 model to perform a tensor compute.

## Overview

Maps Marlin buffers to NEML2 model inputs, executes the model, and maps model outputs back to Marlin
buffers. Configure the NEML2 input file and model via
[!param](/TensorComputes/Solve/NEML2TensorCompute/neml2_input_file) and
[!param](/TensorComputes/Solve/NEML2TensorCompute/neml2_model). Use
[!param](/TensorComputes/Solve/NEML2TensorCompute/marlin_inputs),
[!param](/TensorComputes/Solve/NEML2TensorCompute/neml2_inputs),
[!param](/TensorComputes/Solve/NEML2TensorCompute/neml2_outputs), and
[!param](/TensorComputes/Solve/NEML2TensorCompute/marlin_outputs) to define the mappings: the
$i$-th Marlin input feeds the $i$-th NEML2 input, and the $i$-th NEML2 output is written to the
$i$-th Marlin output, so the two lists of each mapping have the same length. The object has no
`buffer` parameter; its outputs are the `marlin_outputs`. An output that the model does not
produce is an error.

The model runs on the device of the Marlin buffers, except on MPS, which has no double precision,
where it runs on the CPU. The inputs are converted to the model's device and precision, and the
outputs back to Marlin's. [!param](/TensorComputes/Solve/NEML2TensorCompute/cli_args) must be
empty: the NEML2 v3 API does not support additional command line arguments, and setting them is
an error. The object requires Marlin built with NEML2.

## Example Input File Syntax

!listing test/tests/neml2/scalar.i block=TensorComputes

!syntax parameters /TensorComputes/Solve/NEML2TensorCompute

!syntax inputs /TensorComputes/Solve/NEML2TensorCompute

!syntax children /TensorComputes/Solve/NEML2TensorCompute
