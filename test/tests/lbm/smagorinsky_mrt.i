[Domain]
  dim = 2
  nx = 10
  ny = 10
  mesh_mode = DUMMY
  parallel_mode = REAL_SPACE
  periodic_directions = 'X Y'
[]

[Lattice]
  [d2q9]
    type = LBMD2Q9
  []
[]

[TensorBuffers]
  [f]
    type = PlainTensorBuffer
    value_dimensions = Q
  []
  [feq]
    type = PlainTensorBuffer
    value_dimensions = Q
  []
  [fpc]
    type = PlainTensorBuffer
    value_dimensions = Q
  []
  [velocity]
    type = PlainTensorBuffer
    value_dimensions = dim
  []
  [density]
    type = PlainTensorBuffer
  []
  [speed]
    type = PlainTensorBuffer
  []
[]

[TensorComputes]
  [Initialize]
    [initial_density]
      type = ConstantTensor
      buffer = density
      values = 1.0
    []
    [initial_velocity]
      type = ConstantTensor
      buffer = velocity
      values = '0.0 0.0'
    []
    [initial_equilibrium]
      type = LBMEquilibrium
      buffer = feq
      bulk = density
      velocity = velocity
    []
    [initial_distribution]
      type = LBMEquilibrium
      buffer = f
      bulk = density
      velocity = velocity
    []
    [initial_distribution_pc]
      type = LBMEquilibrium
      buffer = fpc
      bulk = density
      velocity = velocity
    []
  []
  [Solve]
    [root]
      [equilibrium]
        type=LBMEquilibrium
        buffer = feq
        bulk = density
        velocity = velocity
      []
      [collision]
        type=LBMSmagorinskyMRTCollision
        buffer = fpc
        f = f
        feq = feq
        tau0 = 1.0
      []
      [density]
        type = LBMComputeDensity
        buffer = density
        f = f
      []
      [velocity]
        type = LBMComputeVelocity
        buffer = velocity
        f = f
        rho = density
        add_body_force = true
        body_force_x = 0.0001
      []
      [speed]
        type = LBMComputeVelocityMagnitude
        buffer = speed
        velocity = velocity
      []
    []
  []
  [Boundary]
    [top]
      type = LBMBounceBack
      buffer = f
      f_old = fpc
      boundary = top
    []
    [bottom]
      type = LBMBounceBack
      buffer = f
      f_old = fpc
      boundary = bottom
    []
  []
[]

[TensorSolver]
  type = LBMStream
  buffer = f
  f_old = fpc
[]

[Problem]
  type = LatticeBoltzmannProblem
  substeps = 11
[]

[Postprocessors]
  [velocity_min]
    type = TensorExtremeValuePostprocessor
    buffer = velocity
    value_type = MIN
  []
  [velocity_max]
    type = TensorExtremeValuePostprocessor
    buffer = velocity
    value_type = MAX
  []
  [speed_min]
    type = TensorExtremeValuePostprocessor
    buffer = speed
    value_type = MIN
  []
  [speed_max]
    type = TensorExtremeValuePostprocessor
    buffer = speed
    value_type = MAX
  []
  [density_min]
    type = TensorExtremeValuePostprocessor
    buffer = density
    value_type = MIN
  []
  [densty_max]
    type = TensorExtremeValuePostprocessor
    buffer = density
    value_type = MAX
  []
[]

[Executioner]
  type = Transient
  num_steps = 5
[]

[Outputs]
  file_base = smagorinsky_mrt
  csv = true
[]
