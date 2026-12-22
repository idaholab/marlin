# Secant solve of u_t = D u_xx - u^3 + s in two substeps per time step, with a source s that is
# NaN at the start of one substep only (t = 0.09, the second substep of the second step at
# dt = 0.06). That solve fails after the first substep of the step moved u, and MOOSE retries the
# step at 0.3 dt, whose substeps never start at t = 0.09. The retried run has to match a run on its
# accepted times that never fails (secant_retry_reference).

D = 0.1

[Domain]
  dim = 1
  nx = 32
  xmax = '${fparse 2 * pi}'
  mesh_mode = DUMMY
[]

[TensorComputes]
  [Initialize]
    [u]
      type = ParsedCompute
      buffer = u
      extra_symbols = true
      expression = 'sin(x) + 0.5'
      expand = REAL
    []
    [D_lap]
      type = ReciprocalLaplacianFactor
      factor = ${D}
      buffer = D_lap
    []
  []

  [Solve]
    [u_bar]
      type = ForwardFFT
      buffer = u_bar
      input = u
    []
    [N]
      type = ParsedCompute
      buffer = N
      inputs = u
      extra_symbols = true
      expression = 'if(abs(t - 0.09) < 1e-9, sqrt(-1), 0) - u^3'
    []
    [N_bar]
      type = ForwardFFT
      buffer = N_bar
      input = N
    []
  []
[]

[TensorSolver]
  type = SecantSolver
  buffer = u
  substeps = 2
  reciprocal_buffer = u_bar
  linear_reciprocal = D_lap
  nonlinear_reciprocal = N_bar
[]

[Problem]
  type = TensorProblem
[]

[Postprocessors]
  [max_u]
    type = TensorExtremeValuePostprocessor
    buffer = u
    value_type = MAX
  []
  [min_u]
    type = TensorExtremeValuePostprocessor
    buffer = u
    value_type = MIN
  []
  [int_u]
    type = TensorIntegralPostprocessor
    buffer = u
  []
[]

[Executioner]
  type = Transient
  num_steps = 3
  [TimeStepper]
    type = ConstantDT
    dt = 0.06
    cutback_factor_at_failure = 0.3
  []
[]

[Outputs]
  csv = true
[]
