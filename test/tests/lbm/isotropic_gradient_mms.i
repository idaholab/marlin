# The isotropic gradient of the D3Q19 lattice against the manufactured field
# phi = sin(x) cos(2 y) sin(z) on a periodic n^3 lattice Boltzmann grid of the box [0, 2 pi]^3.
# The lattice is isotropic to fourth order, so the max error of each component falls at second
# order in the grid spacing.

n = 16

[Domain]
  dim = 3
  nx = ${n}
  ny = ${n}
  nz = ${n}
  xmax = '${fparse 2 * pi}'
  ymax = '${fparse 2 * pi}'
  zmax = '${fparse 2 * pi}'
  device_names = 'cpu'
  parallel_mode = REAL_SPACE
  periodic_directions = 'X Y Z'
[]

[Lattice]
  [d3q19]
    type = LBMD3Q19
  []
[]

[TensorBuffers]
  [phi]
    type = LBMTensorBuffer
    buffer_type = ms
  []
  [grad_x]
    type = LBMTensorBuffer
    buffer_type = ms
  []
  [grad_y]
    type = LBMTensorBuffer
    buffer_type = ms
  []
  [grad_z]
    type = LBMTensorBuffer
    buffer_type = ms
  []
  [error_x]
    type = LBMTensorBuffer
    buffer_type = ms
  []
  [error_y]
    type = LBMTensorBuffer
    buffer_type = ms
  []
  [error_z]
    type = LBMTensorBuffer
    buffer_type = ms
  []
[]

[TensorComputes]
  [Initialize]
    [phi_ic]
      type = ParsedCompute
      buffer = phi
      expression = 'sin(x) * cos(2*y) * sin(z)'
      extra_symbols = true
    []
  []
  [Solve]
    [grad_x_compute]
      type = IsotropicGradient
      buffer = grad_x
      input = phi
      component = x
      periodic_axes = 'X Y Z'
    []
    [grad_y_compute]
      type = IsotropicGradient
      buffer = grad_y
      input = phi
      component = y
      periodic_axes = 'X Y Z'
    []
    [grad_z_compute]
      type = IsotropicGradient
      buffer = grad_z
      input = phi
      component = z
      periodic_axes = 'X Y Z'
    []
    [error_x_compute]
      type = ParsedCompute
      buffer = error_x
      expression = 'abs(grad_x - (cos(x) * cos(2*y) * sin(z)))'
      inputs = grad_x
      extra_symbols = true
    []
    [error_y_compute]
      type = ParsedCompute
      buffer = error_y
      expression = 'abs(grad_y - (-2 * sin(x) * sin(2*y) * sin(z)))'
      inputs = grad_y
      extra_symbols = true
    []
    [error_z_compute]
      type = ParsedCompute
      buffer = error_z
      expression = 'abs(grad_z - (sin(x) * cos(2*y) * cos(z)))'
      inputs = grad_z
      extra_symbols = true
    []
  []
[]

[Postprocessors]
  [max_error_x]
    type = TensorExtremeValuePostprocessor
    buffer = error_x
    value_type = MAX
  []
  [max_error_y]
    type = TensorExtremeValuePostprocessor
    buffer = error_y
    value_type = MAX
  []
  [max_error_z]
    type = TensorExtremeValuePostprocessor
    buffer = error_z
    value_type = MAX
  []
[]

[Problem]
  type = LatticeBoltzmannProblem
[]

[Executioner]
  type = Transient
  # the lattice Boltzmann problem runs the Solve computes from the second step on
  num_steps = 2
[]

[Outputs]
  csv = true
[]
