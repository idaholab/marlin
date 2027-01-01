# Dense polycrystal (no background): stripes A (eta0) | B (eta1, 4 cells) |
# C (eta0) | D (eta1). A and C share eta0 and are separated only by the thin
# grain B (gap 4 <= 2*halo_width), so the tracker must move one of them to the
# free order parameter eta2, including its interface tails inside B and D.
# The sum of all order parameters must not change.

[Domain]
  dim = 2
  nx = 64
  ny = 32
  xmax = 64
  ymax = 32
  mesh_mode = DUMMY
[]

[TensorBuffers]
  [eta0]
  []
  [eta1]
  []
  [eta2]
  []
  [sum]
  []
  [grain_id]
  []
[]

[TensorComputes]
  [Initialize]
    [eta0_ic]
      type = ParsedCompute
      expand = REAL
      buffer = eta0
      extra_symbols = true
      expression = '0.5*(tanh(x+20)-tanh(x-22)) + 0.5*(tanh(x-26)-tanh(x-44))'
    []
    [eta1_ic]
      type = ParsedCompute
      expand = REAL
      buffer = eta1
      extra_symbols = true
      expression = '0.5*(tanh(x-22)-tanh(x-26)) + 0.5*(tanh(x-44)-tanh(x-90))'
    []
    [eta2_ic]
      type = ParsedCompute
      expand = REAL
      buffer = eta2
      extra_symbols = true
      expression = '0*x'
    []
  []

  [Postprocess]
    [tracker]
      type = GrainTracker
      op_buffers = 'eta0 eta1 eta2'
      threshold = 0.1
      halo_width = 6
      grain_id_buffer = grain_id
      on_conflict = error
    []
    [sum]
      type = ParsedCompute
      buffer = sum
      inputs = 'eta0 eta1 eta2'
      expression = 'eta0 + eta1 + eta2'
    []
  []
[]

[Problem]
  type = TensorProblem
[]

[Postprocessors]
  [grains]
    type = GrainTrackerPostprocessor
    grain_tracker = tracker
    value_type = count
  []
  [remapped]
    type = GrainTrackerPostprocessor
    grain_tracker = tracker
    value_type = remapped
  []
  [conflicts]
    type = GrainTrackerPostprocessor
    grain_tracker = tracker
    value_type = conflicts
  []
  [int_eta0]
    type = TensorIntegralPostprocessor
    buffer = eta0
  []
  [int_eta1]
    type = TensorIntegralPostprocessor
    buffer = eta1
  []
  [int_eta2]
    type = TensorIntegralPostprocessor
    buffer = eta2
  []
  [min_sum]
    type = TensorExtremeValuePostprocessor
    buffer = sum
    value_type = MIN
  []
  [max_sum]
    type = TensorExtremeValuePostprocessor
    buffer = sum
    value_type = MAX
  []
[]

[Executioner]
  type = Transient
  num_steps = 2
  dt = 1
[]

[Outputs]
  csv = true
[]
