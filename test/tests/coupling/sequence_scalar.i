# Lattice Boltzmann channel flow and an implicit finite-difference passive scalar on one grid,
# run in sequence every time step (SolverSequence). The grid is in lattice units (dx = 1) and a
# time step is the 10 lattice time units of the flow's substeps. The scalar only diffuses, as a
# single Fourier mode along the periodic x axis (zero flux on the channel walls), so it decays by
# the backward Euler factor g = 1 / (1 + dt D lambda_h) per step, with lambda_h = 2 - 2 cos(2 pi / n)
# the eigenvalue of the 3-point Laplacian; error_max measures the distance to that decay.

n = 16
D = 0.1
dt = 10

[Domain]
  dim = 2
  nx = ${n}
  ny = ${n}
  xmax = ${n}
  ymax = ${n}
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
  [lapT]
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
      values = '0.0 0.0'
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
      expression = 'sin(2*pi*x/${n})'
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
      tau0 = 1.0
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
      add_body_force = true
      body_force_x = 1e-5
    []
    [dTdt_compute]
      type = TimeDerivativeOperator
      buffer = dTdt
      input = T
    []
    [lapT_compute]
      type = CentralLaplacian
      buffer = lapT
      input = T
      factor = '${fparse -D}'
    []
  []
  [Postprocess]
    [gold_compute]
      type = ParsedCompute
      buffer = gold
      expression = 'sin(2*pi*x/${n}) * g^(t/${dt})'
      constant_names = g
      constant_expressions = '${fparse 1 / (1 + dt * D * (2 - 2 * cos(2 * pi / n)))}'
      extra_symbols = true
    []
    [diff_compute]
      type = ParsedCompute
      buffer = diff
      expression = 'abs(T - gold)'
      inputs = 'T gold'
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
      type = TensorNeumannBC
      buffer = T
      boundary = top
    []
    [T_bottom]
      type = TensorNeumannBC
      buffer = T
      boundary = bottom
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
      substeps = ${dt}
    []
    [scalar]
      type = ImplicitFDSolver
      buffer = T
      operators = 'dTdt_compute lapT_compute'
      root_compute = dTdt_compute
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
  [T_max]
    type = TensorExtremeValuePostprocessor
    buffer = T
    value_type = MAX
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
