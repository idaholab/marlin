# Per-grain properties in a dense polycrystal with remapping (the grain
# kinematics are those of grain_tracker_identity.i). Each grain carries
# - phi: a scalar read from a file by grain id, and
# - q: a random orientation (unit quaternion hashed from the grain id).
# phi is written per order parameter (phi0..phi5) and for the dominant grain.
# The property weighted field  sum_c eta_c * phi_c  must equal the analytic
# sum_grains w_g * phi_g  although grains change their order parameter (from
# step 4 on): the per-OP property fields follow the grains through the remaps.
# The two agree up to the interface tails beyond halo_width (max error 0.036)
# until step 6. Later the prescribed field puts grains sharing an order
# parameter closer together than their tails reach (which a tracked simulation
# never does), and the vanishing grain drops below detection.

a = 1.0
c0 = 'exp(-${a}*sqrt((x-12)^2+(y-12)^2))'
c1 = 'exp(-${a}*sqrt((x-46)^2+(y-10)^2))'
c2 = 'exp(-${a}*(sqrt((x-30)^2+(y-30)^2)+3*t))'
c3 = 'exp(-${a}*sqrt((x-10)^2+(y-48)^2))'
c4 = 'exp(-${a}*sqrt((x-52)^2+(y-44)^2))'
c5 = 'exp(-${a}*sqrt((x-32)^2+(y-58)^2))'
sum = '(${c0}+${c1}+${c2}+${c3}+${c4}+${c5})'
# analytic property weighted field (phi of the grains: 1 2 3 4 5 6 for ids 7 3 11 5 2 20)
weighted = '((1*${c0}+2*${c1}+3*${c2}+4*${c3}+5*${c4}+6*${c5})/${sum})'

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
  [phi0]
  []
  [phi1]
  []
  [phi2]
  []
  [phi3]
  []
  [phi4]
  []
  [phi5]
  []
  [phi]
  []
  [q0]
  []
  [q1]
  []
  [q2]
  []
  [q3]
  []
  [q4]
  []
  [q5]
  []
  [mis01]
  []
  [weighted]
  []
  [weighted_exact]
  []
  [weighted_error]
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
    [phi]
      type = GrainProperty
      grain_tracker = tracker
      source = file
      file = grain_phi.dat
      op_buffers = 'phi0 phi1 phi2 phi3 phi4 phi5'
      grain_buffer = phi
    []
    [q]
      type = GrainProperty
      grain_tracker = tracker
      source = random_quaternion
      seed = 5
      op_buffers = 'q0 q1 q2 q3 q4 q5'
    []
    [mis01]
      type = GrainMisorientation
      buffer = mis01
      quaternion_a = q0
      quaternion_b = q1
      symmetry = cubic
      degrees = true
    []
    [weighted]
      type = ParsedCompute
      buffer = weighted
      inputs = 'eta0 eta1 eta2 eta3 eta4 eta5 phi0 phi1 phi2 phi3 phi4 phi5'
      expression = 'eta0*phi0 + eta1*phi1 + eta2*phi2 + eta3*phi3 + eta4*phi4 + eta5*phi5'
    []
    [weighted_exact]
      type = ParsedCompute
      expand = REAL
      buffer = weighted_exact
      extra_symbols = true
      expression = '${weighted}'
    []
    [weighted_error]
      type = ParsedCompute
      buffer = weighted_error
      inputs = 'weighted weighted_exact'
      expression = 'abs(weighted - weighted_exact)'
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
  [int_phi]
    type = TensorIntegralPostprocessor
    buffer = phi
  []
  [int_weighted]
    type = TensorIntegralPostprocessor
    buffer = weighted
  []
  [int_weighted_exact]
    type = TensorIntegralPostprocessor
    buffer = weighted_exact
  []
  [max_weighted_error]
    type = TensorExtremeValuePostprocessor
    buffer = weighted_error
    value_type = MAX
  []
  [int_mis01]
    type = TensorIntegralPostprocessor
    buffer = mis01
  []
[]

[VectorPostprocessors]
  [grain_data]
    type = GrainTrackerData
    grain_tracker = tracker
    properties = 'phi q'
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
