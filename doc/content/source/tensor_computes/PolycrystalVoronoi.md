# PolycrystalVoronoi

!syntax description /TensorComputes/Initialize/PolycrystalVoronoi

## Overview

`PolycrystalVoronoi` initializes the order parameters of a polycrystal with many grains. The grains
are the Voronoi cells of [!param](/TensorComputes/Initialize/PolycrystalVoronoi/num_grains) random
seed points (minimum image distances in the periodic directions of the domain), with diffuse
boundaries. It replaces expression based initial conditions, which become impractical beyond a few
dozen grains, and scales to thousands of grains in three dimensions.

For every cell the nearest and the second nearest seed are determined. With the distance $d$ of the
cell center to the plane bisecting the two seeds, the grain of the nearest seed gets

\begin{equation}
  \eta = \frac12\left(1 + \tanh\frac{2d}{w}\right),
\end{equation}

and the grain of the second nearest seed gets $1-\eta$, where $w$ is the
[!param](/TensorComputes/Initialize/PolycrystalVoronoi/interface_width). The order parameters sum
to one everywhere. Beyond $d = 3w$ the second grain is absent.

### Order parameters

The grains are distributed over the
[!param](/TensorComputes/Initialize/PolycrystalVoronoi/op_buffers) with a graph coloring such that
two grains whose fields overlap, or that own neighboring cells, never share an order parameter. The
least used admissible order parameter is chosen for each grain, which balances the number of grains
per order parameter. If the supplied order parameters do not suffice, the object reports the number
it needs.

Grains on the same order parameter that do not touch may still be closer than the exclusion
distance of a `GrainTracker` (`2*halo_width` cells). The tracker resolves these when it first
runs, on the initial condition, by moving grains to other order parameters. A three dimensional
polycrystal needs roughly 20 to 25 order parameters for an exclusion distance of about a quarter of
the grain diameter; the number grows with the ratio of exclusion distance to grain size.

### Grain ids

[!param](/TensorComputes/Initialize/PolycrystalVoronoi/grain_id_buffer) receives the index of the
nearest seed of every cell. Passing it to the `initial_grain_id_buffer` parameter of the tracker
makes the persistent grain ids equal to the seed indices `0 ... num_grains-1`, independent of the
order in which the tracker finds the grains.

A discretized Voronoi cell is not always connected through cell faces: a sharp corner can end in a
cell that touches the rest of its grain only diagonally. With the default `minimal` connectivity
the tracker counts such cells as separate grains with new ids (a few percent of the grain count in
three dimensions, each a cell or two in size). They are absorbed within the first time steps.

### Implementation

The seed points come from a generator that is part of the object, so they are identical on every
platform, device, and domain decomposition. The search for the two nearest seeds runs on the
compute device over tiles of 32 cells per direction; for each tile only the seeds that can be among
the two nearest of any of its cells are evaluated, so the cost is proportional to the number of
cells. In parallel each rank evaluates its own cells plus one layer; no data is exchanged except
the list of grain pairs for the coloring.

## Example Input File Syntax

!listing test/tests/grain_tracker/polycrystal_voronoi.i block=TensorComputes

`examples/grain_tracker/polycrystal_3d.py` generates a grain growth input with more than a thousand
grains that uses this object.

!syntax parameters /TensorComputes/Initialize/PolycrystalVoronoi

!syntax inputs /TensorComputes/Initialize/PolycrystalVoronoi

!syntax children /TensorComputes/Initialize/PolycrystalVoronoi
