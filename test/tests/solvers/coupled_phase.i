# Implicit (first order) one-way cross-diffusion of a mode with a complex Fourier coefficient,
# against its exact discrete solution:
#
#   u_t = D1 u_xx + D2 v_xx,   v_t = D1 v_xx,   u(0) = 0,   v(0) = sin(x + 0.5).
#
# On the k = 1 mode a step solves alpha u_{n+1} + beta v_{n+1} = u_n and alpha v_{n+1} = v_n, with
# alpha = 1 + dt D1 and beta = dt D2, so after n steps
#
#   v = alpha^-n sin(x + 0.5),   u = -n beta alpha^-(n+1) sin(x + 0.5),
#
# and the integral of a sin(x + 0.5) squared over the period is pi a^2, exactly on the grid. The
# coupling matrix is not symmetric, so its transpose would leave u = 0, and the phase 0.5 gives the
# mode an imaginary part, which the solve has to keep (dropping it leaves only the cos(x) part).
# The Terminator fails a run whose integrals depart from the exact ones by more than 1e-10.

D1 = 0.1
D2 = 0.05
dt = 0.5

[Domain]
  dim = 1
  nx = 16
  xmax = '${fparse 2 * pi}'
  mesh_mode = DUMMY
[]

[TensorComputes]
  [Initialize]
    [u]
      type = ConstantTensor
      buffer = u
      values = 0
    []
    [v]
      type = ParsedCompute
      buffer = v
      extra_symbols = true
      expression = 'sin(x + 0.5)'
      expand = REAL
    []
    [zero]
      type = ConstantReciprocalTensor
      buffer = zero
    []
    [D1]
      type = ReciprocalLaplacianFactor
      factor = ${D1}
      buffer = D1
    []
    [D2]
      type = ReciprocalLaplacianFactor
      factor = ${D2}
      buffer = D2
    []
  []

  [Solve]
    [u_bar]
      type = ForwardFFT
      buffer = u_bar
      input = u
    []
    [v_bar]
      type = ForwardFFT
      buffer = v_bar
      input = v
    []
  []

  [Postprocess]
    [u2]
      type = ParsedCompute
      buffer = u2
      inputs = u
      expression = 'u^2'
    []
    [v2]
      type = ParsedCompute
      buffer = v2
      inputs = v
      expression = 'v^2'
    []
  []
[]

[TensorSolver]
  type = AdamsBashforthMoultonCoupled
  buffer = 'u v'
  reciprocal_buffer = 'u_bar v_bar'
  linear_reciprocal = 'D1 D1'
  # row 0 (the u equation), column 1 (v)
  linear_offdiag_rows = '0'
  linear_offdiag_cols = '1'
  linear_offdiag = 'D2'
  nonlinear_reciprocal = 'zero zero'
  predictor_order = 1
[]

[Problem]
  type = TensorProblem
[]

[Postprocessors]
  [int_u2]
    type = TensorIntegralPostprocessor
    buffer = u2
  []
  [int_v2]
    type = TensorIntegralPostprocessor
    buffer = v2
  []
  [error]
    type = ParsedPostprocessor
    pp_names = 'int_u2 int_v2'
    constant_names = 'D1 D2 dt PI'
    constant_expressions = '${D1} ${D2} ${dt} ${fparse pi}'
    expression = 'n := t / dt; alpha := 1 + dt * D1; beta := dt * D2;
                  abs(int_v2 - PI * alpha^(-2 * n)) + abs(int_u2 - PI * (n * beta)^2 * alpha^(-2 * n - 2))'
    use_t = true
  []
[]

[UserObjects]
  [exact_check]
    type = Terminator
    expression = 'error > 1e-10'
    error_level = ERROR
    message = 'The coupled solve departs from the exact discrete cross-diffusion of the mode'
  []
[]

[Executioner]
  type = Transient
  num_steps = 10
  dt = ${dt}
[]

[Outputs]
  csv = true
[]
