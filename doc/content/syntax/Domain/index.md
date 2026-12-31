# Domain System

The `Domain` block defines the regular grid every solver runs on: its dimension, number of
cells and extent, its parallel decomposition (an FFT slab or pencil decomposition, or
`parallel_mode = REAL_SPACE` with halo exchanges), the periodic directions, the compute
devices and the floating point precision, and the mesh Marlin creates to match it. Its
parameters are documented under the [DomainAction](DomainAction.md) docs.

## Example Input File Syntax

!listing test/tests/lbm/channel2D.i block=Domain

!syntax list /Domain objects=True actions=False subsystems=False

!syntax list /Domain objects=False actions=False subsystems=True

!syntax list /Domain objects=False actions=True subsystems=False
