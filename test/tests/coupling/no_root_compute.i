# A sequence whose second solver has no root compute (error check).
D = 0.5
n = 32
[Domain]
  dim = 2
  nx = ${n}
  ny = ${n}
  xmax = 1
  ymax = 1
  parallel_mode = REAL_SPACE
  periodic_directions = 'X Y'
[]
[TensorBuffers]
  [u]
  []
  [dudt_u]
  []
  [lap_u]
  []
  [v]
  []
  [dvdt_v]
  []
  [lap_v]
  []
[]
[TensorComputes]
  [Initialize]
    [u_ic]
      type = ParsedCompute
      buffer = u
      expression = 'exp(-((x - 0.5)^2 + (y - 0.5)^2) / 0.005)'
      extra_symbols = true
    []
    [v_ic]
      type = ParsedCompute
      buffer = v
      expression = 'exp(-((x - 0.5)^2 + (y - 0.5)^2) / 0.005)'
      extra_symbols = true
    []
  []
  [Solve]
    [dudt]
      type = TimeDerivativeOperator
      buffer = dudt_u
      input = u
    []
    [lap]
      type = CentralLaplacian
      buffer = lap_u
      input = u
      factor = '${fparse -D}'
    []
    [dvdt]
      type = TimeDerivativeOperator
      buffer = dvdt_v
      input = v
    []
    [lapv]
      type = CentralLaplacian
      buffer = lap_v
      input = v
      factor = '${fparse -D}'
    []
  []
[]
[TensorSolver]
  type = SolverSequence
  solvers = 'a b'
  [Solvers]
    [a]
      type = ImplicitFDSolver
      buffer = u
      operators = 'dudt lap'
      root_compute = dudt
    []
    [b]
      # no root_compute
      type = ImplicitFDSolver
      buffer = v
      operators = 'dvdt lapv'
    []
  []
[]

[Postprocessors]
  [max_u]
    type = TensorExtremeValuePostprocessor
    buffer = u
    value_type = MAX
  []
  [max_v]
    type = TensorExtremeValuePostprocessor
    buffer = v
    value_type = MAX
  []
[]
[Problem]
  type = TensorProblem
[]
[Executioner]
  type = Transient
  num_steps = 2
  [TimeStepper]
    type = TensorSolveIterationAdaptiveDT
    dt = 0.008
    min_iterations = 0
    max_iterations = 1000
  []
[]
[Outputs]
  csv = true
[]
