# Graetz problem: heat transfer to a fully developed laminar flow between parallel plates. The
# parabolic velocity u = 6 U y (H - y) / H^2 carries fluid at T = 1 through the inlet (left face)
# into a channel with walls at T = 0 (top and bottom). Downstream the bulk (mixing-cup) temperature
# T_b = int u T dy / int u dy decays as exp(-mu x), where mu is the first eigenvalue of the
# Graetz problem with axial conduction, alpha (phi'' + mu^2 phi) + mu u phi = 0, phi = 0 on the
# walls (mu H^2 alpha^-1 -> 7.5407, the Nusselt number Nu = 7.54 of the hydraulic diameter 2H, as
# the Peclet number U H / alpha grows).
#
# The steady state is reached by implicit diffusion steps with the advection as the explicit
# source (UpwindAdvection), until T changes by less than 1e-9 per step. decay_rate is mu measured
# between the columns at x = 3 and x = 6. graetz.py solves the same discrete scheme directly
# (sparse LU) for its exact steady rate, 0.366454173644; decay_error is the relative distance to
# it. That rate is first-order accurate: 1.43% below the Graetz eigenvalue 0.371773 at this grid
# (16 cells across), 0.64% below at 32 cells.

H = 1
U = 1
Pe = 20
ny = 16
L = 8
x1 = 3
x2 = 6
alpha = ${fparse U * H / Pe}
h = ${fparse H / ny}

[Domain]
  dim = 2
  nx = ${fparse L / h}
  ny = ${ny}
  xmax = ${L}
  ymax = ${H}
  mesh_mode = DUMMY
  parallel_mode = REAL_SPACE
[]

[TensorBuffers]
  [T]
  []
  [dTdt]
  []
  [diffusion]
  []
  [adv]
  []
  [ux]
  []
  [uy]
  []
  [velocity]
    type = PlainTensorBuffer
    value_dimensions = dim
  []
  [flux1]
  []
  [flow1]
  []
  [flux2]
  []
  [flow2]
  []
[]

[TensorComputes]
  [Initialize]
    [initial_T]
      type = ConstantTensor
      buffer = T
      values = 0
    []
    [initial_ux]
      type = ParsedCompute
      buffer = ux
      expression = '6 * ${U} * y * (${H} - y) / ${H}^2'
      extra_symbols = true
    []
    [initial_uy]
      type = ConstantTensor
      buffer = uy
      values = 0
    []
    [initial_velocity]
      type = StackTensors
      buffer = velocity
      inputs = 'ux uy'
    []
  []
  [Solve]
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
      open_boundaries = 'left right'
    []
  []
  [Postprocess]
    # u T and u on the cell column at x = x1 and x = x2 (zero elsewhere), whose integrals give T_b
    [flux1_compute]
      type = ParsedCompute
      buffer = flux1
      expression = 'ux * T * (abs(x - ${x1} - ${fparse h / 2}) < ${fparse h / 4})'
      inputs = 'ux T'
      extra_symbols = true
    []
    [flow1_compute]
      type = ParsedCompute
      buffer = flow1
      expression = 'ux * (abs(x - ${x1} - ${fparse h / 2}) < ${fparse h / 4})'
      inputs = ux
      extra_symbols = true
    []
    [flux2_compute]
      type = ParsedCompute
      buffer = flux2
      expression = 'ux * T * (abs(x - ${x2} - ${fparse h / 2}) < ${fparse h / 4})'
      inputs = 'ux T'
      extra_symbols = true
    []
    [flow2_compute]
      type = ParsedCompute
      buffer = flow2
      expression = 'ux * (abs(x - ${x2} - ${fparse h / 2}) < ${fparse h / 4})'
      inputs = ux
      extra_symbols = true
    []
  []
  [BCs]
    [inlet]
      type = TensorDirichletBC
      buffer = T
      boundary = left
      value = 1
    []
    [outlet]
      type = TensorNeumannBC
      buffer = T
      boundary = right
    []
    [bottom]
      type = TensorDirichletBC
      buffer = T
      boundary = bottom
      value = 0
    []
    [top]
      type = TensorDirichletBC
      buffer = T
      boundary = top
      value = 0
    []
  []
[]

[TensorSolver]
  type = ImplicitFDSolver
  buffer = T
  operators = 'dTdt_compute diffusion_compute'
  source = adv
  root_compute = adv_compute
  l_tol = 1e-12
[]

[Problem]
  type = TensorProblem
[]

[Postprocessors]
  [flux1]
    type = TensorIntegralPostprocessor
    buffer = flux1
    execute_on = 'INITIAL TIMESTEP_END'
    outputs = none
  []
  [flow1]
    type = TensorIntegralPostprocessor
    buffer = flow1
    execute_on = 'INITIAL TIMESTEP_END'
    outputs = none
  []
  [flux2]
    type = TensorIntegralPostprocessor
    buffer = flux2
    execute_on = 'INITIAL TIMESTEP_END'
    outputs = none
  []
  [flow2]
    type = TensorIntegralPostprocessor
    buffer = flow2
    execute_on = 'INITIAL TIMESTEP_END'
    outputs = none
  []
  [decay_rate]
    type = ParsedPostprocessor
    expression = 'if(flux2 > 0, log((flux1 / flow1) / (flux2 / flow2)) / ${fparse x2 - x1}, 0)'
    pp_names = 'flux1 flow1 flux2 flow2'
  []
  [decay_error]
    type = ParsedPostprocessor
    expression = 'abs(decay_rate / 0.366454173644 - 1)'
    pp_names = decay_rate
  []
  [T_change]
    type = TensorIntegralChangePostprocessor
    buffer = T
  []
[]

[UserObjects]
  [steady]
    type = Terminator
    expression = 'T_change < 1e-9'
    execute_on = TIMESTEP_END
  []
[]

[Executioner]
  type = Transient
  # the explicit advection's Courant number max(u) dt / h = 0.96
  dt = 0.04
  num_steps = 5000
[]

[Outputs]
  csv = true
[]
