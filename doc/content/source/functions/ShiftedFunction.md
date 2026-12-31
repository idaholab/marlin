# ShiftedFunction

!syntax description /Functions/ShiftedFunction

## Overview

Evaluates the coupled [!param](/Functions/ShiftedFunction/function) $g$ at a location shifted by
[!param](/Functions/ShiftedFunction/shift) $\vec s$ and a time shifted by
[!param](/Functions/ShiftedFunction/delta_t) $\Delta t$:

!equation
f(t, \vec x) = g(t + \Delta t, \vec x + \vec s)

The time derivative, the gradient, and the time integral are those of $g$, evaluated at the same
shifted location and times. Both shifts are controllable.

## Example Input File Syntax

In the test below, `b` shifts the function `a`, and `c` is the absolute difference between `b` and
the shifted expression written out by hand.

!listing test/tests/misc/shiftedfunction.i block=Functions

!syntax parameters /Functions/ShiftedFunction

!syntax inputs /Functions/ShiftedFunction

!syntax children /Functions/ShiftedFunction
