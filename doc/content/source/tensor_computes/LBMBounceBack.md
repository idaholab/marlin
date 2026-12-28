# LBMBounceBack

!syntax description /TensorComputes/BCs/LBMBounceBack

## Overview

Halfway bounce-back, a no-slip wall: after streaming, every population that entered a boundary cell
from outside the fluid is replaced by the post-collision population of the same cell in the
opposite direction,

!equation
f_i(\mathbf{x}_b) = f^{\star}_{\bar{\imath}}(\mathbf{x}_b),

with $f^{\star}$ the previous substep's populations of
[!param](/TensorComputes/BCs/LBMBounceBack/f_old) (normally the post-collision distribution) and
$\bar{\imath}$ the direction opposite to $i$. The boundary is one of

- a domain face (`left`, `right`, `bottom`, `top`, `front`, `back`): the incoming directions of
  every face cell are set. [!param](/TensorComputes/BCs/LBMBounceBack/exclude_corners_x)
  (`_y`, `_z`) leaves out the first and last cells of the face along that axis, e.g. the corners
  that a face shares with the faces at either end of the axis;
- `wall`: the solid cells of the binary media
  ([!param](/Problem/TensorProblem/binary_media) of the [TensorProblem.md], `0` marks a solid).
  The wall layer is the fluid cells next to a solid cell, and in each of them the directions that
  streamed in from a solid cell are set.

`region` is accepted but sets nothing for this boundary condition.

## Usage with binary media

With a binary media, the domain faces and the solid obstacles are separate boundaries:

1. a face of the domain that is not periodic needs a boundary condition of its own
   (`boundary = left`, ...), see [TensorProblem.md];
2. the solid cells of the media need `boundary = wall`. Without it, a fluid cell next to a solid
   receives no populations from the solid side, as the solid cells hold zeros.

## Example Input File Syntax

Bounce-back walls on two faces of a channel:

!listing test/tests/lbm/channel2D.i block=TensorComputes/BCs

Bounce-back on the solid cells of a binary media:

!listing test/tests/lbm/obstacle.i block=TensorComputes/BCs/wall

!syntax parameters /TensorComputes/BCs/LBMBounceBack

!syntax inputs /TensorComputes/BCs/LBMBounceBack

!syntax children /TensorComputes/BCs/LBMBounceBack
