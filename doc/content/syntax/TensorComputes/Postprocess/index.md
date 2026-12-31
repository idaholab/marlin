# Postprocess System

Tensor operators under this system are executed at the end of a MOOSE timestep, right before output occurs.
Postprocess operators allow for the computation of outputted postprocessed fields, like for example a Fourier
filtered version of a microstructure. Dependency resolution is applied to automatically sort the execution
order of dependent operators.

## Overview

The postprocess computes run after the initial conditions and at the end of every time step,
before the `[TensorOutputs]`, the buffer to AuxVariable mappings and the MOOSE postprocessors of
that step. They run in every time step, including the steps an output skips with its
`time_step_interval`.

## Example Input File Syntax

A low-pass filter of the Swift-Hohenberg order parameter, for output:

!listing examples/swift_hohenberg/rotating_grain.i block=TensorComputes/Postprocess

!syntax list /TensorComputes/Postprocess objects=True actions=False subsystems=False

!syntax list /TensorComputes/Postprocess objects=False actions=False subsystems=True

!syntax list /TensorComputes/Postprocess objects=False actions=True subsystems=False
