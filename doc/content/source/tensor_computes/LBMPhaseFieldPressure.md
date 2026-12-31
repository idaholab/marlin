# LBMPhaseFieldPressure

!syntax description /TensorComputes/Solve/LBMPhaseFieldPressure

## Overview

Evaluates the macroscopic pressure of the phase-field lattice Boltzmann model from the
pressure-based hydrodynamic distribution $g$ (see [LBMPressureCorrectedEquilibrium.md]),

!equation
p = \frac{c_s^2}{1 - w_0}\left[\sum_{i \neq 0} g_i + \frac{\Delta t}{2}(\rho_l - \rho_g)\,\mathbf{u}\cdot\nabla\phi + \rho\,s_0(\mathbf{u})\right],
\qquad s_0(\mathbf{u}) = -\frac{w_0\, \mathbf{u}\cdot\mathbf{u}}{2 c_s^2},

in lattice units ($\Delta t = 1$), with $w_0$ the rest weight of the lattice. Provide the
distribution function via [!param](/TensorComputes/Solve/LBMPhaseFieldPressure/f), velocity via
[!param](/TensorComputes/Solve/LBMPhaseFieldPressure/velocity), gradient via
[!param](/TensorComputes/Solve/LBMPhaseFieldPressure/grad_phi), and density via
[!param](/TensorComputes/Solve/LBMPhaseFieldPressure/rho). Liquid and gas densities are set with
[!param](/TensorComputes/Solve/LBMPhaseFieldPressure/rho_l) and
[!param](/TensorComputes/Solve/LBMPhaseFieldPressure/rho_g) (numbers or names of scalar constants
of the [TensorProblem.md]).

## Example Input File Syntax

!listing test/tests/lbm/phase.i re=^(?P<content>\s*\[pressure\]\s*type = LBMPhaseFieldPressure.*?\[\])

!syntax parameters /TensorComputes/Solve/LBMPhaseFieldPressure

!syntax inputs /TensorComputes/Solve/LBMPhaseFieldPressure

!syntax children /TensorComputes/Solve/LBMPhaseFieldPressure
