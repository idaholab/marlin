# AddTensorOutputAction

!syntax description /TensorOutputs/AddTensorOutputAction

## Overview

The `AddTensorOutputAction` builds every object under `[TensorOutputs]`, e.g. an
[XDMFTensorOutput.md], and adds it to the [TensorProblem.md]. The outputs write buffers directly,
without a mesh; see [TensorOutputs](syntax/TensorOutputs/index.md).

## Example Input File Syntax

!listing test/tests/tensor_compute/group.i block=TensorOutputs

!syntax parameters /TensorOutputs/AddTensorOutputAction
