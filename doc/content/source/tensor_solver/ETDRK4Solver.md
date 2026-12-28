# ETDRK4Solver

!syntax description /TensorSolver/ETDRK4Solver

Fourth-order exponential time differencing integrator for split-operator problems
$\partial_t \hat u = L \hat u + \hat N(u, t)$. The solver applies the Runge-Kutta ETD scheme of
Cox and Matthews (2002), which integrates the linear reciprocal term $L$ exactly over each
substep $h$ and the nonlinear term $\hat N$ to fourth order. With $z = L h$, the stages are

!equation
\begin{aligned}
a &= e^{z/2} \hat u_n + Q \hat N(u_n, t_n), \\
b &= e^{z/2} \hat u_n + Q \hat N(a, t_n + h/2), \\
c &= e^{z/2} a + Q \left(2 \hat N(b, t_n + h/2) - \hat N(u_n, t_n)\right), \\
\hat u_{n+1} &= e^{z} \hat u_n + f_1 \hat N(u_n, t_n) + 2 f_2 \left(\hat N(a, t_n + h/2) + \hat N(b, t_n + h/2)\right) + f_3 \hat N(c, t_n + h),
\end{aligned}

with $Q = (e^{z/2} - 1)/L$ and

!equation
\begin{aligned}
f_1 &= h \frac{-4 - z + e^z (4 - 3z + z^2)}{z^3}, &
f_2 &= h \frac{2 + z + e^z (z - 2)}{z^3}, &
f_3 &= h \frac{-4 - 3z - z^2 + e^z (4 - z)}{z^3}.
\end{aligned}

These closed forms cancel catastrophically for small $|z|$, so for $|z| < 1$ (including the $k = 0$
mode, $z = 0$) their Taylor series in $z$ is used. The coefficients are rebuilt only when $L$ or
$h$ changes. Each stage evaluates the nonlinear term at its own time, so a time-dependent
$\hat N$ is integrated to fourth order. The optional
[!param](/TensorSolver/ETDRK4Solver/substeps) parameter subdivides each transient step.

$\hat u$ is the [!param](/TensorSolver/ETDRK4Solver/reciprocal_buffer), $L$ the
[!param](/TensorSolver/ETDRK4Solver/linear_reciprocal) (`0` for $L = 0$) and $\hat N$ the
[!param](/TensorSolver/ETDRK4Solver/nonlinear_reciprocal) of a variable
[!param](/TensorSolver/ETDRK4Solver/buffer); the root compute writes $\hat u$ and $\hat N$ from
the variables. Several variables advance together: each stage sets all of them (transformed back
to real space) before the root compute evaluates their nonlinear terms.

## Example Input File Syntax

!listing test/tests/solvers/etdrk4_diffusion.i block=TensorSolver

!syntax parameters /TensorSolver/ETDRK4Solver

!syntax inputs /TensorSolver/ETDRK4Solver

!syntax children /TensorSolver/ETDRK4Solver
