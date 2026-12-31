# TensorOutputs System

The `TensorOutputs` system is a custom asynchronous Marlin output system that directly writes tensor data to files without
projection to a mesh. At the time of outputting it creates CPU copies of all tensors slated for output (their owned cells,
without ghost layers) and launches the respective `TensorOutputs` in a separate thread. This allows the simulation to progress
while data is written to disk, resulting in a high compute device utilization. An [XDMFTensorOutput.md] that writes HDF5 with a
libhdf5 that is not thread-safe runs in the main thread instead.

Each output names its buffers with `buffer` and runs on `execute_on` (`INITIAL` and `TIMESTEP_END` by
default, optionally `FINAL`), at the `TIMESTEP_END` of every `time_step_interval`-th time step.

## Example Input File Syntax

!listing examples/swift_hohenberg/swifthohenberg.i block=TensorOutputs

!syntax list /TensorOutputs objects=True actions=False subsystems=False

!syntax list /TensorOutputs objects=False actions=False subsystems=True

!syntax list /TensorOutputs objects=False actions=True subsystems=False
