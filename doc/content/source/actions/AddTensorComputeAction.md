# AddTensorComputeAction

!syntax description /TensorComputes/Solve/AddTensorComputeAction

## Overview

The `AddTensorComputeAction` builds the computes of the three compute stages and adds each one to
its stage in the [TensorProblem.md]:

| Block | When the computes run |
| :- | :- |
| `[TensorComputes/Initialize]` | once, at the start, as initial conditions |
| `[TensorComputes/Solve]` | in every time step, by the solver through its root compute (in every substep) |
| `[TensorComputes/Postprocess]` | at the start of the run and at the end of every time step, before the tensor outputs |

The problem orders the computes of each stage by their dependencies (the buffers they read and
write). The boundary conditions are not computes of a stage; `[TensorComputes/BCs]` has its own
action, [AddTensorBCAction.md].

A block without `type` is a [ComputeGroup.md], and the action adds its sub-blocks to the group's
[!param](/TensorComputes/Solve/ComputeGroup/computes). Computes can be grouped this way up to five
levels deep, e.g. to give a solver its root compute.

## Example Input File Syntax

The group `cahn_hilliard` (no `type`) holds four computes and is the root compute of the solver:

!listing test/tests/cahnhilliard/cahnhilliard_explicit.i block=TensorComputes TensorSolver

!syntax parameters /TensorComputes/Solve/AddTensorComputeAction
