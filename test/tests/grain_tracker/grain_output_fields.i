# Output fields of a tracked polycrystal: the persistent id of the dominant grain
# (integer), the index of the dominant order parameter (integer) and the order
# parameter overlap sum_{i!=j} eta_i*eta_j that marks the grain boundaries.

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
      grain_id_buffer = grain_id
      grain_id_buffer_type = int32
      on_conflict = error
    []
    [dominant_op]
      type = DominantOrderParameter
      buffer = dominant_op
      op_buffers = 'gr0 gr1 gr2 gr3 gr4 gr5 gr6 gr7 gr8 gr9 gr10 gr11 gr12 gr13 gr14 gr15 gr16 gr17'
      grain_tracker = tracker
    []
    [overlap]
      type = GrainBoundaryOverlap
      buffer = overlap
      op_buffers = 'gr0 gr1 gr2 gr3 gr4 gr5 gr6 gr7 gr8 gr9 gr10 gr11 gr12 gr13 gr14 gr15 gr16 gr17'
      grain_tracker = tracker
    []
    # the same quantity from the parsed sum and sum of squares
    [overlap_check]
      type = ParsedCompute
      buffer = overlap_check
      inputs = 'sum bnds overlap'
      expression = 'abs(sum^2-bnds-overlap)'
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

[TensorOutputs]
  [xdmf]
    type = XDMFTensorOutput
    buffer = 'grain_id dominant_op overlap'
    output_mode = 'CELL CELL CELL'
    enable_hdf5 = true
  []
[]

[Postprocessors]
  [int_overlap]
    type = TensorIntegralPostprocessor
    buffer = overlap
  []
  [max_overlap]
    type = TensorExtremeValuePostprocessor
    buffer = overlap
    value_type = MAX
  []
  [max_overlap_error]
    type = TensorExtremeValuePostprocessor
    buffer = overlap_check
    value_type = MAX
  []
  [max_dominant_op]
    type = TensorExtremeValuePostprocessor
    buffer = dominant_op
    value_type = MAX
  []
  [min_dominant_op]
    type = TensorExtremeValuePostprocessor
    buffer = dominant_op
    value_type = MIN
  []
  [sum_dominant_op]
    type = TensorIntegralPostprocessor
    buffer = dominant_op
  []
  [max_grain_id]
    type = TensorExtremeValuePostprocessor
    buffer = grain_id
    value_type = MAX
  []
  [sum_grain_id]
    type = TensorIntegralPostprocessor
    buffer = grain_id
  []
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
