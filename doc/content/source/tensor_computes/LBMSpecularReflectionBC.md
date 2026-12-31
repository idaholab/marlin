# LBMSpecularReflectionBC

!syntax description /TensorComputes/BCs/LBMSpecularReflectionBC

This compute object implements a combination of bounce-back and specular reflection boundary conditions for rarefied gas flows in Lattice Boltzmann simulations. It is designed for use with complex solid geometries defined through `binary_media` and is currently limited to D2Q9 stencils.

## Overview

At each boundary node (a fluid cell of the wall layer, next to a solid), the post-collision population $f^{\star}_i$ of every direction $i$ the lookup table blocks (see below) is split into two parts:

$$ f_{\bar{\imath}} = r \cdot f^{\star}_i \quad \text{(bounce-back, replacing what streamed in)} $$

$$ f_{\mathrm{sr}(i)} \mathrel{+}= (1 - r) \cdot f^{\star}_i \quad \text{(specular reflection)} $$

with $\bar{\imath}$ the direction opposite to $i$, $\mathrm{sr}(i)$ its specular reflection direction from the table, and $f^{\star}$ the previous substep's state of [!param](/TensorComputes/BCs/LBMSpecularReflectionBC/f_old) (normally the post-collision distribution). All bounce-back parts are written first, then the specular parts are added. $r$ is a per-node combination coefficient computed from the local Knudsen number ([!param](/TensorComputes/BCs/LBMSpecularReflectionBC/local_Knudsen_number)) once, at the first application:

$$ \sigma = 1 - \log_{10}(1 + \text{Kn}^{0.7})$$
$$ \sigma_v = \frac{2 - \sigma}{\sigma}$$
$$ A_1 = 1 - 0.1817 \, \sigma_v $$
$$ r = \frac{1}{1 + \sqrt{\pi / 6} \, A_1 \, \sigma_v} $$

When $r = 1$ the scheme reduces to pure bounce-back, and a smaller $r$ reflects more specularly. The formula gives $0.5 \le r \le 1$ for $\text{Kn}$ up to about 7; beyond that $r$ leaves $[0, 1]$, and the object does not check it.

### Boundary Type Classification

Each boundary node is classified by encoding the connectivity of its 9 D2Q9 neighbors (fluid vs. solid) into a 9-bit binary number. A precomputed lookup table of 52 known boundary types maps this code to the specular reflection direction for each lattice velocity, and marks the directions where streaming is not allowed, which receive the combined bounce-back / specular treatment. These are the directions to a solid neighbor and, for most types, also some directions to a fluid neighbor. A code outside the table is an error.

### Requirements

- A binary media ([!param](/Problem/TensorProblem/binary_media) of the [TensorProblem.md]) must identify solid and fluid regions; without one the run stops with an error.
- Only `boundary = wall` is supported: a domain face or `region` sets nothing.
- Only the D2Q9 lattice is supported; any other lattice is an error.

## Example Input File Syntax

!listing examples/lbm/rarefied_gas/channel.i block=TensorComputes/BCs/wall

!syntax parameters /TensorComputes/BCs/LBMSpecularReflectionBC

!syntax inputs /TensorComputes/BCs/LBMSpecularReflectionBC

!syntax children /TensorComputes/BCs/LBMSpecularReflectionBC
