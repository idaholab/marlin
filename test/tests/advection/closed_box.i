# Upwind advection in a closed box, by forward Euler: a rotating velocity field, nonzero on the
# domain faces, with walls on every face (no open_boundaries) and a solid block of the media in
# the middle, with a velocity inside it too. No flux crosses the walls or the solid faces, so the
# integral of T is conserved to round-off (T_integral) and T stays exactly at its initial zero in
# the solid (T_solid_max). T stays nonnegative (T_min): the time step is below the upwind Courant
# limit, max |u_x| + |u_y| = 0.4 cells per step.

n = 16

[Domain]
  dim = 2
  nx = ${n}
  ny = ${n}
  xmax = ${n}
  ymax = ${n}
  mesh_mode = DUMMY
  parallel_mode = REAL_SPACE
[]

[TensorBuffers]
  [T]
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
  [media]
    type = PlainTensorBuffer
    dtype = int
  []
  [T_solid]
  []
[]

[TensorComputes]
  [Initialize]
    [initial_media]
      type = ParsedCompute
      buffer = media
      # 0 (solid) in the block 6 < x, y < 10
      expression = 'if(x > 6 & x < 10 & y > 6 & y < 10, 0, 1)'
      extra_symbols = true
      is_integer = true
    []
    [initial_T]
      type = ParsedCompute
      buffer = T
      expression = '(1 + x) * media'
      inputs = media
      extra_symbols = true
    []
    [initial_ux]
      type = ParsedCompute
      buffer = ux
      expression = '0.2 * sin(pi*y/${n})'
      extra_symbols = true
    []
    [initial_uy]
      type = ParsedCompute
      buffer = uy
      expression = '-0.2 * sin(pi*x/${n})'
      extra_symbols = true
    []
    [initial_velocity]
      type = StackTensors
      buffer = velocity
      inputs = 'ux uy'
    []
  []
  [Solve]
    [adv_compute]
      type = UpwindAdvection
      buffer = adv
      input = T
      velocity = velocity
    []
  []
  [Postprocess]
    [T_solid_compute]
      type = ParsedCompute
      buffer = T_solid
      expression = 'abs(T) * (1 - media)'
      inputs = 'T media'
    []
  []
  [BCs]
    [left]
      type = TensorNeumannBC
      buffer = T
      boundary = left
    []
    [right]
      type = TensorNeumannBC
      buffer = T
      boundary = right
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
  binary_media = media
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
  [T_solid_max]
    type = TensorExtremeValuePostprocessor
    buffer = T_solid
    value_type = MAX
  []
[]

[Executioner]
  type = Transient
  num_steps = 10
  dt = 1
[]

[Outputs]
  csv = true
[]
