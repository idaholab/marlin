# Upwind advection of a profile by a uniform velocity u = (1, 0) on a periodic grid, explicit
# through the source of an implicit solve with no diffusion: T^{n+1} = T^n - dt div(u T^n), forward
# Euler. With u dt / dx = 1 the upwind flux moves T exactly one cell per step. error_max is the
# distance to the profile shifted by t cells, and T_integral is conserved.

n = 16

[Domain]
  dim = 2
  nx = ${n}
  ny = ${n}
  xmax = ${n}
  ymax = ${n}
  mesh_mode = DUMMY
  parallel_mode = REAL_SPACE
  periodic_directions = 'X Y'
[]

[TensorBuffers]
  [T]
  []
  [dTdt]
  []
  [adv]
  []
  [velocity]
    type = PlainTensorBuffer
    value_dimensions = dim
  []
  [gold]
  []
  [diff]
  []
[]

[TensorComputes]
  [Initialize]
    [initial_T]
      type = ParsedCompute
      buffer = T
      # a step in x times a mode in y; the cell centers are at integer + 0.5
      expression = 'if(x < 4, 1, 0) * (2 + sin(2*pi*y/${n}))'
      extra_symbols = true
    []
    [initial_velocity]
      type = ConstantTensor
      buffer = velocity
      values = '1 0'
    []
  []
  [Solve]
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
    []
  []
  [Postprocess]
    [gold_compute]
      type = ParsedCompute
      buffer = gold
      # the step shifted by t cells, wrapped around the periodic x axis
      expression = 'if(x - t - ${n} * floor((x - t) / ${n}) < 4, 1, 0) * (2 + sin(2*pi*y/${n}))'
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
  type = ImplicitFDSolver
  buffer = T
  operators = 'dTdt_compute'
  source = adv
  root_compute = adv_compute
  l_tol = 1e-13
[]

[Problem]
  type = TensorProblem
[]

[Postprocessors]
  [T_integral]
    type = TensorIntegralPostprocessor
    buffer = T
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
  dt = 1
[]

[Outputs]
  csv = true
[]
