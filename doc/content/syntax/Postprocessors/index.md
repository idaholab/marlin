# Postprocessors System

Marlin adds postprocessors that reduce a tensor buffer (named by `buffer`) to a number, e.g. its
average ([TensorAveragePostprocessor.md]), integral ([TensorIntegralPostprocessor.md]), extreme
value ([TensorExtremeValuePostprocessor.md]) or the integral of its absolute change since its
previous state ([TensorIntegralChangePostprocessor.md]). They run like any MOOSE postprocessor;
at the end of a time step they see the buffers after the `[TensorComputes/Postprocess]` computes
of that step.

## Example Input File Syntax

!listing examples/swift_hohenberg/swifthohenberg.i block=Postprocessors

!syntax list /Postprocessors objects=True actions=False subsystems=False

!syntax list /Postprocessors objects=False actions=False subsystems=True

!syntax list /Postprocessors objects=False actions=True subsystems=False
