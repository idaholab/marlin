# AdamsBashforthMoulton

!syntax description /TensorSolver/AdamsBashforthMoulton

## Overview

Semi\-implicit time integrator using Adams\-Bashforth prediction and Adams\-Moulton correction. It
integrates one or more variables

!equation
\frac{\partial \hat u}{\partial t} = L(\mathbf{k})\, \hat u + \hat N(u, t)

in reciprocal space, where $L$ is the
[!param](/TensorSolver/AdamsBashforthMoulton/linear_reciprocal) (`0` for none) and $\hat N$ the
[!param](/TensorSolver/AdamsBashforthMoulton/nonlinear_reciprocal) of a variable
[!param](/TensorSolver/AdamsBashforthMoulton/buffer), which the root compute writes from the
current state together with the transform $\hat u$ in
[!param](/TensorSolver/AdamsBashforthMoulton/reciprocal_buffer). The linear term is implicit
and the nonlinear term explicit. Every substep $h$ predicts with the Adams-Bashforth method of
order $p$, the [!param](/TensorSolver/AdamsBashforthMoulton/predictor_order),

!equation
\hat u_{n+1} = \frac{\hat u_n + h \sum_{i=0}^{p-1} \beta_i \hat N_{n-i}}{1 - h L},

and transforms $\hat u_{n+1}$ back into the buffer. The previous $\hat N$ come from the history of
the nonlinear buffer, so the order starts at 1 and rises as the history fills. In a time step
whose size differs from the previous one, the first `predictor_order - 1` substeps use first
order.

[!param](/TensorSolver/AdamsBashforthMoulton/corrector_steps) (none by default) Adams-Moulton
corrector steps follow the prediction. Each one runs the root compute at the predicted state and
time $t_{n+1}$ and recomputes

!equation
\hat u_{n+1} = \frac{\hat u_n + h \left(\alpha_0 \hat N_{n+1} + \sum_{i=1}^{q-1} \alpha_i \hat N_{n+1-i}\right)}{1 - h L}

with order $q$, the [!param](/TensorSolver/AdamsBashforthMoulton/corrector_order), again limited
by the available history (second order in the first `corrector_order - 1` substeps of a step
whose size changed). With `corrector_order = 1` the corrector steps run the root compute but
leave the predicted values unchanged.

The orders range from 1 to 5. [!param](/TensorSolver/AdamsBashforthMoulton/substeps) subdivides
each time step into substeps $h = \Delta t / \mathrm{substeps}$. The variables of one solver are
integrated together, each with its own linear and nonlinear term.

## Example Input File Syntax

!listing test/tests/tensor_compute/group.i block=TensorSolver

Two variables, with corrector steps:

!listing test/tests/solvers/diagonal.i block=TensorSolver

!syntax parameters /TensorSolver/AdamsBashforthMoulton

!syntax inputs /TensorSolver/AdamsBashforthMoulton

!syntax children /TensorSolver/AdamsBashforthMoulton
