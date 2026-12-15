# Limited upwind advection of a profile by a uniform velocity u = (ux, uy) on a periodic grid,
# explicit through the source of an implicit solve with no diffusion (forward Euler), at the
# Courant number (|u_x| + |u_y|) dt / dx = 3/8 for the diagonal u = (1, 1/2). After t = n the
# exact profile is back in x and shifted by n/2 in y; error_max and error_mean are the distance to
# it, and T_integral is conserved. With step = 0 the profile is smooth, one period of a product of
# sines: the limited second-order face values have a third of the mean error of first-order
# upwinding (limiter = none), and with uy = 0 they converge at second order (n = 32, 64, 128).
# With step = 1 it is a square pulse, which the total variation diminishing limiters keep between
# its initial bounds 0 and 1 (T_min and T_max).

n = 32
limiter = van_leer
step = 0
ux = 1
uy = 0.5
# the cell center (x, y) of the profile at time t, wrapped into the periodic grid
xs = '(x - ${ux} * t - ${n} * floor((x - ${ux} * t) / ${n}))'
ys = '(y - ${uy} * t - ${n} * floor((y - ${uy} * t) / ${n}))'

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
      expression = '${step} * if(abs(x - 8) < 4 & abs(y - 8) < 4, 1, 0)
                    + (1 - ${step}) * (1 + sin(2*pi*x/${n}) * sin(2*pi*y/${n}))'
      extra_symbols = true
    []
    [initial_velocity]
      type = ConstantTensor
      buffer = velocity
      values = '${ux} ${uy}'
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
      limiter = ${limiter}
    []
  []
  [Postprocess]
    [gold_compute]
      type = ParsedCompute
      buffer = gold
      expression = '${step} * if(abs(${xs} - 8) < 4 & abs(${ys} - 8) < 4, 1, 0)
                    + (1 - ${step}) * (1 + sin(2*pi*${xs}/${n}) * sin(2*pi*${ys}/${n}))'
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
  [T_min]
    type = TensorExtremeValuePostprocessor
    buffer = T
    value_type = MIN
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
  [error_mean]
    type = TensorAveragePostprocessor
    buffer = diff
  []
[]

[Executioner]
  type = Transient
  num_steps = ${fparse 4 * n}
  dt = 0.25
[]

[Outputs]
  csv = true
  time_step_interval = 32
[]
