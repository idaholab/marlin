# Rayleigh-Benard convection: a lattice Boltzmann flow (D2Q9, BGK) driven by the Boussinesq
# buoyancy of a finite-difference temperature, which the flow advects (SolverSequence). The
# temperature solve is implicit diffusion with the explicit UpwindAdvection of the flow's velocity
# as its source. Hot bottom wall, cold top wall (half-way bounce-back for the flow, a Dirichlet
# condition on the same faces for T), periodic in x with aspect ratio 2, Pr = 0.71. The grid is in
# lattice units: dx = 1 and a time step of `substeps` lattice time units, below the advection's
# Courant limit max(u) substeps <= 1.
#
# Nu = H q_wall / (alpha (T_H - T_C)) is the bottom wall's mean heat flux over the conduction
# flux. Below the onset of convection (Ra_c = 1708) a perturbation decays and Nu = 1 (to the
# lattice's compressibility, 2e-6); at Ra = 5000 steady rolls carry heat, Nu = 2.187 on this
# coarse grid. With 32, 64 and 128 cells across (tau = 0.8, 20 substeps) Nu is 2.1591, 2.1131 and
# 2.1104, converging to 2.1103. The double-distribution lattice Boltzmann temperature of the
# Rayleigh-Benard example (examples/lbm/Rayleigh-Benard) at the same Ra and Pr gives 1.849, 2.159
# and 2.151 on those grids: within 2% of that limit at 128 cells, with a thermal wall on the
# boundary nodes and a first-order wall gradient.

Nx = 32
Ny = 16
TH = 1.05
TC = 0.95
T0 = 1.0
tau = 0.6
nu = ${fparse (tau - 0.5) / 3}
Pr = 0.71
alpha = ${fparse nu / Pr}
Ra = 5000
g = ${fparse Ra * nu * alpha / ((TH - TC) * Ny^3)}
substeps = 4

[Domain]
  dim = 2
  nx = ${Nx}
  ny = ${Ny}
  xmax = ${Nx}
  ymax = ${Ny}
  mesh_mode = DUMMY
  parallel_mode = REAL_SPACE
  periodic_directions = 'X'
[]

[Lattice]
  [d2q9]
    type = LBMD2Q9
  []
[]

[TensorBuffers]
  [f]
    type = PlainTensorBuffer
    value_dimensions = Q
  []
  [feq]
    type = PlainTensorBuffer
    value_dimensions = Q
  []
  [fpc]
    type = PlainTensorBuffer
    value_dimensions = Q
  []
  [density]
  []
  [velocity]
    type = PlainTensorBuffer
    value_dimensions = dim
  []
  [F]
    type = PlainTensorBuffer
    value_dimensions = dim
  []
  [T]
  []
  [dTdt]
  []
  [diffusion]
  []
  [adv]
  []
  [wall_flux]
  []
[]

[TensorComputes]
  [Initialize]
    [density]
      type = ConstantTensor
      buffer = density
      values = 1
    []
    [velocity]
      type = ConstantTensor
      buffer = velocity
      values = '0 0'
    []
    [temperature]
      type = ParsedCompute
      buffer = T
      # the conduction profile and a perturbation of one roll pair
      expression = '${TH} - (${TH} - ${TC}) * y / ${Ny} + 0.001 * sin(2*pi*x/${Nx}) * sin(pi*y/${Ny})'
      extra_symbols = true
    []
    [feq0]
      type = LBMEquilibrium
      buffer = feq
      bulk = density
      velocity = velocity
    []
    [f0]
      type = LBMEquilibrium
      buffer = f
      bulk = density
      velocity = velocity
    []
    [fpc0]
      type = LBMEquilibrium
      buffer = fpc
      bulk = density
      velocity = velocity
    []
  []
  [Solve]
    [flow]
      type = ComputeGroup
      computes = 'Fluid_density Fluid_velocity Compute_forces Equilibrium_fluid Collision_fluid Apply_forces'
    []
    [Fluid_density]
      type = LBMComputeDensity
      buffer = density
      f = f
    []
    [Fluid_velocity]
      type = LBMComputeVelocity
      buffer = velocity
      f = f
      rho = density
      forces = F
      enable_forces = true
    []
    [Compute_forces]
      type = LBMComputeForces
      buffer = F
      rho0 = 1
      temperature = T
      T0 = ${T0}
      enable_buoyancy = true
      gravity = ${g}
    []
    [Equilibrium_fluid]
      type = LBMEquilibrium
      buffer = feq
      bulk = density
      velocity = velocity
    []
    [Collision_fluid]
      type = LBMBGKCollision
      buffer = fpc
      f = f
      feq = feq
      tau0 = ${tau}
    []
    [Apply_forces]
      type = LBMApplyForces
      buffer = fpc
      velocity = velocity
      rho = density
      forces = F
      tau0 = ${tau}
    []
    [dTdt_compute]
      type = TimeDerivativeOperator
      buffer = dTdt
      input = T
    []
    [diffusion_compute]
      type = CentralLaplacian
      buffer = diffusion
      input = T
      factor = ${fparse -alpha}
    []
    [adv_compute]
      type = UpwindAdvection
      buffer = adv
      input = T
      velocity = velocity
    []
  []
  [Postprocess]
    # the bottom wall's heat flux, -dT/dy = 2 (T_H - T) / dy from the first cell row, on that row
    [wall_flux_compute]
      type = ParsedCompute
      buffer = wall_flux
      expression = 'if(y < 1, 2 * (${TH} - T), 0)'
      inputs = T
      extra_symbols = true
    []
  []
  [BCs]
    [top]
      type = LBMBounceBack
      buffer = f
      f_old = fpc
      boundary = top
    []
    [bottom]
      type = LBMBounceBack
      buffer = f
      f_old = fpc
      boundary = bottom
    []
    [T_top]
      type = TensorDirichletBC
      buffer = T
      boundary = top
      value = ${TC}
    []
    [T_bottom]
      type = TensorDirichletBC
      buffer = T
      boundary = bottom
      value = ${TH}
    []
  []
[]

[TensorSolver]
  type = SolverSequence
  solvers = 'flow heat'
  [Solvers]
    [flow]
      type = LBMSolver
      buffer = f
      f_old = fpc
      root_compute = flow
      substeps = ${substeps}
    []
    [heat]
      type = ImplicitFDSolver
      buffer = T
      operators = 'dTdt_compute diffusion_compute'
      source = adv
      root_compute = adv_compute
    []
  []
[]

[Problem]
  type = TensorProblem
[]

[Postprocessors]
  [flux_avg]
    type = TensorAveragePostprocessor
    buffer = wall_flux
    outputs = none
  []
  # the row is 1 of Ny, and alpha (T_H - T_C) / H the conduction flux
  [Nu]
    type = ParsedPostprocessor
    expression = 'flux_avg * ${Ny} * ${Ny} / ${fparse (TH - TC)}'
    pp_names = flux_avg
  []
  [u_max]
    type = TensorExtremeValuePostprocessor
    buffer = velocity
    value_type = MAX
  []
[]

[Executioner]
  type = Transient
  num_steps = 2000
  dt = ${substeps}
[]

[Outputs]
  csv = true
  time_step_interval = 250
[]
