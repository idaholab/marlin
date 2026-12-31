# Lattice Boltzmann flow and finite-difference advection on a grid in physical units
# (SolverSequence). The lattice spacing is the grid spacing dx and a lattice time unit is the time
# step over the flow's substeps, dt_lattice = dt / substeps, so a lattice velocity u_lattice is the
# physical velocity u_lattice dx / dt_lattice. The flow is a uniform velocity at equilibrium in a
# periodic box, which stays uniform; at u_lattice = 1 / substeps it moves one cell per step, and so
# does T: UpwindAdvection scales the lattice velocity to physical units with factor = dx /
# dt_lattice, and at a Courant number of one moves T exactly one cell per step (error_max is the
# distance to the shifted profile).

n = 16
dx = 0.5
dt = 2
substeps = 10
dt_lattice = ${fparse dt / substeps}
u_lattice = ${fparse 1 / substeps}

[Domain]
  dim = 2
  nx = ${n}
  ny = ${n}
  xmax = ${fparse n * dx}
  ymax = ${fparse n * dx}
  mesh_mode = DUMMY
  parallel_mode = REAL_SPACE
  periodic_directions = 'X Y'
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
  [velocity]
    type = PlainTensorBuffer
    value_dimensions = dim
  []
  [density]
  []
  [T]
  []
  [dTdt]
  []
  [adv]
  []
  [gold]
  []
  [diff]
  []
[]

[TensorComputes]
  [Initialize]
    [initial_density]
      type = ConstantTensor
      buffer = density
      values = 1.0
    []
    [initial_velocity]
      type = ConstantTensor
      buffer = velocity
      values = '${u_lattice} 0.0'
    []
    [initial_equilibrium]
      type = LBMEquilibrium
      buffer = feq
      bulk = density
      velocity = velocity
    []
    [initial_distribution]
      type = LBMEquilibrium
      buffer = f
      bulk = density
      velocity = velocity
    []
    [initial_distribution_pc]
      type = LBMEquilibrium
      buffer = fpc
      bulk = density
      velocity = velocity
    []
    [initial_T]
      type = ParsedCompute
      buffer = T
      # a step in x times a mode in y (cell centers at (i + 1/2) dx)
      expression = 'if(x < ${fparse 4 * dx}, 1, 0) * (2 + sin(2*pi*y/${fparse n * dx}))'
      extra_symbols = true
    []
  []
  [Solve]
    [flow]
      type = ComputeGroup
      computes = 'equilibrium collision density_compute velocity_compute'
    []
    [equilibrium]
      type = LBMEquilibrium
      buffer = feq
      bulk = density
      velocity = velocity
    []
    [collision]
      type = LBMBGKCollision
      buffer = fpc
      f = f
      feq = feq
      tau0 = 0.8
    []
    [density_compute]
      type = LBMComputeDensity
      buffer = density
      f = f
    []
    [velocity_compute]
      type = LBMComputeVelocity
      buffer = velocity
      f = f
      rho = density
    []
    [dTdt_compute]
      type = TimeDerivativeOperator
      buffer = dTdt
      input = T
    []
    [adv_compute]
      type = UpwindAdvection
      buffer = adv
      input = T
      velocity = velocity
      # the lattice velocity in physical units
      factor = ${fparse dx / dt_lattice}
    []
  []
  [Postprocess]
    [gold_compute]
      type = ParsedCompute
      buffer = gold
      # the step shifted by one cell (dx) per step, t / dt cells, around the periodic x axis
      expression = 's := x - t / ${dt} * ${dx}; L := ${fparse n * dx};
                    if(s - L * floor(s / L) < ${fparse 4 * dx}, 1, 0) * (2 + sin(2*pi*y/L))'
      extra_symbols = true
    []
    [diff_compute]
      type = ParsedCompute
      buffer = diff
      expression = 'abs(T - gold)'
      inputs = 'T gold'
    []
  []
[]

[TensorSolver]
  type = SolverSequence
  solvers = 'flow scalar'
  [Solvers]
    [flow]
      type = LBMSolver
      buffer = f
      f_old = fpc
      root_compute = flow
      substeps = ${substeps}
    []
    [scalar]
      type = ImplicitFDSolver
      buffer = T
      operators = 'dTdt_compute'
      source = adv
      root_compute = adv_compute
      l_tol = 1e-13
    []
  []
[]

[Problem]
  type = TensorProblem
[]

[Postprocessors]
  [ux_max]
    type = TensorExtremeValuePostprocessor
    buffer = velocity
    value_type = MAX
  []
  [T_integral]
    type = TensorIntegralPostprocessor
    buffer = T
  []
  [error_max]
    type = TensorExtremeValuePostprocessor
    buffer = diff
    value_type = MAX
  []
[]

[Executioner]
  type = Transient
  num_steps = 5
  dt = ${dt}
[]

[Outputs]
  csv = true
[]
