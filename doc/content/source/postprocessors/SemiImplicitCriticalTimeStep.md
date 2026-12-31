# SemiImplicitCriticalTimeStep

!syntax description /UserObjects/SemiImplicitCriticalTimeStep

## Overview

Estimates a critical time step for semi-implicit integration from the reciprocal-space
representation $\hat L(\vec k)$ of a linear operator, provided in the buffer
[!param](/Postprocessors/SemiImplicitCriticalTimeStep/buffer):

!equation
\Delta t_c = \frac{1}{\max_{\vec k} |\hat L(\vec k)|}

The maximum is taken over all entries of the buffer and over the MPI ranks. If the operator is zero
everywhere, the result is $10^{30}$. The [!param](/Postprocessors/SemiImplicitCriticalTimeStep/c)
parameter is currently not used in the computation.

## Example Input File Syntax

!listing test/tests/cahnhilliard/cahnhilliard.i block=Postprocessors/min_c

!syntax parameters /UserObjects/SemiImplicitCriticalTimeStep

!syntax inputs /UserObjects/SemiImplicitCriticalTimeStep

!syntax children /UserObjects/SemiImplicitCriticalTimeStep
