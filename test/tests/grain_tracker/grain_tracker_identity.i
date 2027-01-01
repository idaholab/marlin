# Identity tracking in a dense polycrystal. Six grains form a diffuse weighted
# Voronoi tessellation (softmax of the seed distances) on four order
# parameters; two more order parameters are free. The central grain shrinks
# with time and disappears. The remaining grains then meet within the exclusion
# distance, so grains sharing an order parameter are remapped (they never touch). The grains carry the ids of a user supplied grain id
# map (7 3 11 5 2 20), which must persist through shape changes and remaps.
# The order parameters are prescribed functions of time (recomputed every
# step), so the same remap is repeated every step.

a = 1.0
c0 = 'exp(-${a}*sqrt((x-12)^2+(y-12)^2))'
c1 = 'exp(-${a}*sqrt((x-46)^2+(y-10)^2))'
c2 = 'exp(-${a}*(sqrt((x-30)^2+(y-30)^2)+3*t))'
c3 = 'exp(-${a}*sqrt((x-10)^2+(y-48)^2))'
c4 = 'exp(-${a}*sqrt((x-52)^2+(y-44)^2))'
c5 = 'exp(-${a}*sqrt((x-32)^2+(y-58)^2))'
sum = '(${c0}+${c1}+${c2}+${c3}+${c4}+${c5})'

[Domain]
  dim = 2
  nx = 64
  ny = 64
  xmax = 64
  ymax = 64
  mesh_mode = DUMMY
[]

[TensorBuffers]
  [eta0]
  []
  [eta1]
  []
  [eta2]
  []
  [eta3]
  []
  [eta4]
  []
  [eta5]
  []
  [ic_id]
  []
  [grain_id]
  []
  [grain_id2]
  []
[]

[TensorComputes]
  [Initialize]
    [eta0_ic]
      type = ParsedCompute
      expand = REAL
      buffer = eta0
      extra_symbols = true
      expression = '(${c0}+${c5})/${sum}'
    []
    [eta1_ic]
      type = ParsedCompute
      expand = REAL
      buffer = eta1
      extra_symbols = true
      expression = '(${c1}+${c3})/${sum}'
    []
    [eta2_ic]
      type = ParsedCompute
      expand = REAL
      buffer = eta2
      extra_symbols = true
      expression = '${c4}/${sum}'
    []
    [eta3_ic]
      type = ParsedCompute
      expand = REAL
      buffer = eta3
      extra_symbols = true
      expression = '${c2}/${sum}'
    []
    [eta4_ic]
      type = ParsedCompute
      expand = REAL
      buffer = eta4
      extra_symbols = true
      expression = '0*x'
    []
    [eta5_ic]
      type = ParsedCompute
      expand = REAL
      buffer = eta5
      extra_symbols = true
      expression = '0*x'
    []
    # user numbering of the grains (-1 where no grain dominates)
    [ic_id_ic]
      type = ParsedCompute
      expand = REAL
      buffer = ic_id
      extra_symbols = true
      expression = '-1 + if(${c0}/${sum}>0.5,8,0) + if(${c1}/${sum}>0.5,4,0) + if(${c2}/${sum}>0.5,12,0) + if(${c3}/${sum}>0.5,6,0) + if(${c4}/${sum}>0.5,3,0) + if(${c5}/${sum}>0.5,21,0)'
    []
  []

  [Solve]
    [eta0]
      type = ParsedCompute
      expand = REAL
      buffer = eta0
      extra_symbols = true
      expression = '(${c0}+${c5})/${sum}'
    []
    [eta1]
      type = ParsedCompute
      expand = REAL
      buffer = eta1
      extra_symbols = true
      expression = '(${c1}+${c3})/${sum}'
    []
    [eta2]
      type = ParsedCompute
      expand = REAL
      buffer = eta2
      extra_symbols = true
      expression = '${c4}/${sum}'
    []
    [eta3]
      type = ParsedCompute
      expand = REAL
      buffer = eta3
      extra_symbols = true
      expression = '${c2}/${sum}'
    []
    [eta4]
      type = ParsedCompute
      expand = REAL
      buffer = eta4
      extra_symbols = true
      expression = '0*x'
    []
    [eta5]
      type = ParsedCompute
      expand = REAL
      buffer = eta5
      extra_symbols = true
      expression = '0*x'
    []
  []

  [Postprocess]
    [tracker]
      type = GrainTracker
      op_buffers = 'eta0 eta1 eta2 eta3 eta4 eta5'
      threshold = 0.1
      halo_width = 5
      grain_id_buffer = grain_id
      initial_grain_id_buffer = ic_id
      on_conflict = error
    []
    [grain_id_square]
      type = ParsedCompute
      buffer = grain_id2
      inputs = grain_id
      expression = 'grain_id^2'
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
  [nucleated]
    type = GrainTrackerPostprocessor
    grain_tracker = tracker
    value_type = nucleated
  []
  [split]
    type = GrainTrackerPostprocessor
    grain_tracker = tracker
    value_type = split
  []
  [absorbed]
    type = GrainTrackerPostprocessor
    grain_tracker = tracker
    value_type = absorbed
  []
  [vanished]
    type = GrainTrackerPostprocessor
    grain_tracker = tracker
    value_type = vanished
  []
  # fingerprints of the persistent id field
  [int_id]
    type = TensorIntegralPostprocessor
    buffer = grain_id
  []
  [int_id2]
    type = TensorIntegralPostprocessor
    buffer = grain_id2
  []
  [max_id]
    type = TensorExtremeValuePostprocessor
    buffer = grain_id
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
