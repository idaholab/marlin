# Order of accuracy of the Adams-Bashforth predictor: u' = -u + 6 t^5 + t^6, u(0) = 0, with the
# exact solution u = t^6, spatially constant and with no linear part, so the explicit
# Adams-Bashforth formula is all that acts. The order ramps up from 1 as the history fills.
#
# error_scaled is |u - 1| / h^order at t_end = 1. Measured for order = 5: 151 at h = 0.1 and 149 at
# h = 0.05 (fifth order); the Terminator stops a run above 300, which AB4 (693, 1610) and AB5 with
# the first weight 190/720 instead of 1901/720 (1.9e5, 7.5e6) exceed.

order = 5
h = 0.1
steps = 10
t_end = '${fparse h * steps}'
bound = 300

[Domain]
  dim = 1
  nx = 4
  mesh_mode = DUMMY
[]

[TensorComputes]
  [Initialize]
    [u]
      type = ConstantTensor
      buffer = u
      values = 0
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
      expression = '-u + 6 * t^5 + t^6'
    []
    [N_bar]
      type = ForwardFFT
      buffer = N_bar
      input = N
    []
  []
[]

[TensorSolver]
  type = AdamsBashforthMoulton
  buffer = u
  reciprocal_buffer = u_bar
  linear_reciprocal = 0
  nonlinear_reciprocal = N_bar
  predictor_order = ${order}
[]

[Problem]
  type = TensorProblem
[]

[Postprocessors]
  [u_max]
    type = TensorExtremeValuePostprocessor
    buffer = u
    value_type = MAX
  []
  [error_scaled]
    type = ParsedPostprocessor
    pp_names = u_max
    # zero before t_end
    constant_names = 'h t_end order'
    constant_expressions = '${h} ${t_end} ${order}'
    expression = 'if(t > t_end - h / 2, abs(u_max - t^6) / h^order, 0)'
    use_t = true
  []
[]

[UserObjects]
  [order_check]
    type = Terminator
    expression = 'error_scaled > ${bound}'
    error_level = ERROR
    message = 'The Adams-Bashforth error at t_end exceeds the bound times h^order'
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
