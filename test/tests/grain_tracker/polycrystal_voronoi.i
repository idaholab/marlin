# PolycrystalVoronoi initial condition in 3D: 30 grains of a periodic Voronoi
# tessellation on 18 order parameters. The tracker takes the grain ids from the
# initial condition and resolves the proximity conflicts that remain (the
# initial condition only keeps touching grains on different order parameters).

[Domain]
  dim = 3
  nx = 56
  ny = 56
  nz = 56
  xmax = 22.4
  ymax = 22.4
  zmax = 22.4
  periodic_directions = 'X Y Z'
  mesh_mode = DUMMY
[]

[TensorComputes]
  [Initialize]
    [grains]
      type = PolycrystalVoronoi
      op_buffers = 'gr0 gr1 gr2 gr3 gr4 gr5 gr6 gr7 gr8 gr9 gr10 gr11 gr12 gr13 gr14 gr15 gr16 gr17'
      grain_id_buffer = initial_grain_id
      num_grains = 30
      seed = 3
      min_seed_distance = 3.5
      interface_width = 1.6
    []
  []

  [Postprocess]
    [tracker]
      type = GrainTracker
      op_buffers = 'gr0 gr1 gr2 gr3 gr4 gr5 gr6 gr7 gr8 gr9 gr10 gr11 gr12 gr13 gr14 gr15 gr16 gr17'
      threshold = 0.1
      halo_width = 2
      initial_grain_id_buffer = initial_grain_id
      on_conflict = error
    []
    [sum]
      type = ParsedCompute
      buffer = sum
      inputs = 'gr0 gr1 gr2 gr3 gr4 gr5 gr6 gr7 gr8 gr9 gr10 gr11 gr12 gr13 gr14 gr15 gr16 gr17'
      expression = 'gr0+gr1+gr2+gr3+gr4+gr5+gr6+gr7+gr8+gr9+gr10+gr11+gr12+gr13+gr14+gr15+gr16+gr17'
    []
    [bnds]
      type = ParsedCompute
      buffer = bnds
      inputs = 'gr0 gr1 gr2 gr3 gr4 gr5 gr6 gr7 gr8 gr9 gr10 gr11 gr12 gr13 gr14 gr15 gr16 gr17'
      expression = 'gr0^2+gr1^2+gr2^2+gr3^2+gr4^2+gr5^2+gr6^2+gr7^2+gr8^2+gr9^2+gr10^2+gr11^2+gr12^2+gr13^2+gr14^2+gr15^2+gr16^2+gr17^2'
    []
  []
[]

[Problem]
  type = TensorProblem
[]

[Postprocessors]
  [count]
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
  [int_bnds]
    type = TensorIntegralPostprocessor
    buffer = bnds
  []
  [int_gr0]
    type = TensorIntegralPostprocessor
    buffer = gr0
  []
  [int_gr17]
    type = TensorIntegralPostprocessor
    buffer = gr17
  []
[]

[VectorPostprocessors]
  [grain_data]
    type = GrainTrackerData
    grain_tracker = tracker
  []
[]

[Executioner]
  type = Transient
  num_steps = 1
  dt = 1
[]

[Outputs]
  csv = true
[]
