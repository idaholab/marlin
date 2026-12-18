# GrainProperty

!syntax description /TensorComputes/Postprocess/GrainProperty

## Overview

`GrainProperty` attaches a property with one or more components (for example a crystal
orientation) to the persistent grain ids maintained by a `GrainTracker` and provides it as fields.
It belongs in the `[TensorComputes/Postprocess]` group next to the tracker and is automatically
executed after it. The fields are recomputed in every tracking step of the tracker and keep their
values in between, so computes of the `Solve` group can read them.

### Values

A grain receives its value once, when its id is first seen, and keeps it for its lifetime:

- A grain that split off another grain takes the value of its parent
  ([!param](/TensorComputes/Postprocess/GrainProperty/inherit_from_parent)).
- All other grains draw from the [!param](/TensorComputes/Postprocess/GrainProperty/source):

  - `constant`: [!param](/TensorComputes/Postprocess/GrainProperty/default_value).
  - `random`: uniform in [!param](/TensorComputes/Postprocess/GrainProperty/range) for each
    component.
  - `random_quaternion`: a uniformly distributed random rotation as a unit quaternion with the
    components $(w, x, y, z)$.
  - `file`: a text file with one row `id v1 ... vk` per grain (`#` starts a comment). Grains
    whose id is not listed get the default value. Combine this with the
    `initial_grain_id_buffer` parameter of the tracker, which makes the grains carry the ids of
    a user supplied grain id map.

The random sources are a hash of the seed, the grain id, and the component. They hold no generator
state, so the values do not depend on the domain decomposition or on the order in which grains
appear.

### Fields

- [!param](/TensorComputes/Postprocess/GrainProperty/op_buffers): one buffer per order parameter
  of the tracker. Buffer $c$ holds the value of the grain that occupies order parameter $c$ within
  `halo_width` cells of each cell. Inside a grain boundary these buffers provide the properties of
  both adjacent grains, which is what pairwise models (misorientation dependent energies and
  mobilities) need. When the tracker moves a grain to another order parameter, its property moves
  with it.
- [!param](/TensorComputes/Postprocess/GrainProperty/grain_buffer): the value of the grain that
  owns each cell (the grain with the largest order parameter).

Cells without a grain hold the
[!param](/TensorComputes/Postprocess/GrainProperty/background_value). Properties with more than
one component are stored in a trailing tensor dimension.

A property weighted field $\sum_c \eta_c\, p_c$ built from the per-order-parameter buffers is
independent of the order parameter assignment. Between tracking steps a grain boundary may move
by at most `halo_width` minus the interface half width before a per-order-parameter field no
longer covers the interface.

## Example Input File Syntax

!listing test/tests/grain_tracker/grain_tracker_properties.i block=TensorComputes/Postprocess/phi

!syntax parameters /TensorComputes/Postprocess/GrainProperty

!syntax inputs /TensorComputes/Postprocess/GrainProperty

!syntax children /TensorComputes/Postprocess/GrainProperty
