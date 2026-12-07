# Order of accuracy of ETDRK4 with a nonlinear term that depends on u and t:
# u_t = D u_xx - r u + cos(t) sin(x), u(0) = sin(x), on the periodic [0, 2 pi).
# The solution stays a(t) sin(x) with a' = (-D - r) a + cos(t), a(0) = 1, so with c = D + r
# a(t) = exp(-c t) (1 - c / (1 + c^2)) + (sin(t) + c cos(t)) / (1 + c^2).
# The linear part -D k^2 is integrated exactly and -r u + cos(t) sin(x) is the nonlinear term N.
#
# amplitude is a(t), the projection of u onto sin(x) (exact on the grid for this mode), and
# error_scaled is |amplitude - a(t_end)| / h^4 at t_end = 1: 0.0026 at both h = 0.1 and h = 0.05
# (fourth order). The Terminator stops a run above 0.1, which the scheme with every stage
# evaluated at t_n (129, 1030) and the scheme before the fix (3.5e5, 3.0e9) exceed.

D = 1.0
r = 1.0
h = 0.1
steps = 10
t_end = '${fparse h * steps}'

[Domain]
  dim = 1
  nx = 16
  xmax = '${fparse 2*pi}'
  mesh_mode = DUMMY
[]

[TensorComputes]
  [Initialize]
    [u]
      type = ParsedCompute
      buffer = u
      extra_symbols = true
      expression = 'sin(x)'
    []
    [L]
      type = ReciprocalLaplacianFactor
      factor = ${D}
      buffer = L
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
      expression = '-${r} * u + cos(t) * sin(x)'
    []
    [N_bar]
      type = ForwardFFT
      buffer = N_bar
      input = N
    []
  []

  [Postprocess]
    [u_sin]
      type = ParsedCompute
      buffer = u_sin
      inputs = u
      extra_symbols = true
      expression = 'u * sin(x) / pi'
    []
  []
[]

[TensorSolver]
  type = ETDRK4Solver
  buffer = u
  reciprocal_buffer = u_bar
  linear_reciprocal = L
  nonlinear_reciprocal = N_bar
[]

[Problem]
  type = TensorProblem
[]

[Postprocessors]
  [amplitude]
    type = TensorIntegralPostprocessor
    buffer = u_sin
  []
  [error_scaled]
    type = ParsedPostprocessor
    pp_names = amplitude
    # zero before t_end
    constant_names = 'c h t_end'
    constant_expressions = '${fparse D + r} ${h} ${t_end}'
    expression = 'if(t > t_end - h / 2, abs(amplitude - (exp(-c * t) * (1 - c / (1 + c^2)) + (sin(t) + c * cos(t)) / (1 + c^2))) / h^4, 0)'
    use_t = true
  []
[]

[UserObjects]
  [fourth_order]
    type = Terminator
    expression = 'error_scaled > 0.1'
    error_level = ERROR
    message = 'The ETDRK4 error at t_end exceeds 0.1 h^4: the scheme is not fourth order'
  []
[]

[Executioner]
  type = Transient
  # a step count, not end_time: MOOSE would shorten the last step by round-off
  num_steps = ${steps}
  dt = ${h}
[]

[Outputs]
  csv = true
[]
