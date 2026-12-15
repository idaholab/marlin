# Upwind advection through open faces, by forward Euler at u dt / dx = 1: a uniform velocity
# u = (velocity, 0) enters through one x face, where a Dirichlet condition gives T = 2, and leaves
# through the other (no condition is applied there: outflow carries the cell's value). The walls
# on y carry no flux, so with T = 1 in the channel the inflow value marches in one cell per step
# and the initial value leaves through the outflow face: T = 2 for x < t and 1 elsewhere
# (error_max, the distance to that profile, is zero), whichever way the flow runs (velocity = -1
# with the inflow on the right face).

n = 8
velocity = 1
inflow = left
outflow = right

[Domain]
  dim = 2
  nx = ${n}
  ny = 4
  xmax = ${n}
  ymax = 4
  mesh_mode = DUMMY
  parallel_mode = REAL_SPACE
[]

[TensorBuffers]
  [T]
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
      type = ConstantTensor
      buffer = T
      values = 1
    []
    [initial_velocity]
      type = ConstantTensor
      buffer = velocity
      values = '${velocity} 0'
    []
  []
  [Solve]
    [adv_compute]
      type = UpwindAdvection
      buffer = adv
      input = T
      velocity = velocity
      open_boundaries = '${inflow} ${outflow}'
    []
  []
  [Postprocess]
    [gold_compute]
      type = ParsedCompute
      buffer = gold
      # the cells the inflow reached, counted from the inflow face
      expression = 'if((${velocity} > 0) * (x < t) + (${velocity} < 0) * (x > ${n} - t), 2, 1)'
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
    [inflow]
      type = TensorDirichletBC
      buffer = T
      boundary = ${inflow}
      value = 2
    []
    [outflow]
      type = TensorNeumannBC
      buffer = T
      boundary = ${outflow}
    []
    [bottom]
      type = TensorNeumannBC
      buffer = T
      boundary = bottom
    []
    [top]
      type = TensorNeumannBC
      buffer = T
      boundary = top
    []
  []
[]

[TensorSolver]
  type = RealSpaceForwardEuler
  buffer = T
  time_derivative = adv
  root_compute = adv_compute
[]

[Problem]
  type = TensorProblem
[]

[Postprocessors]
  [T_average]
    type = TensorAveragePostprocessor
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
  num_steps = 4
  dt = 1
[]

[Outputs]
  csv = true
[]
