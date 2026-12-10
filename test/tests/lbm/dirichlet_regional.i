[Domain]
  dim = 2
  nx = 11
  ny = 11
  mesh_mode=DUMMY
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
  [T]
    type = PlainTensorBuffer
  []
  [velocity]
    type = PlainTensorBuffer
    value_dimensions = dim
  []
  [binary_media]
    type = PlainTensorBuffer
    file = binary_regional.h5
    dtype = int
  []
[]

[TensorComputes]
  [Initialize]
    [init_T]
      type = ConstantTensor
      buffer = T
      values = 1.0
    []
    [equilibrium]
      type = LBMEquilibrium
      buffer = feq
      bulk = T
      velocity = velocity
    []
    [non_equilibrium]
      type = LBMEquilibrium
      buffer = f
      bulk = T
      velocity = velocity
    []
    [post_collision_equilibrium]
      type = LBMEquilibrium
      buffer = fpc
      bulk = T
      velocity = velocity
    []
  []
  [Solve]
    [T]
      type = LBMComputeDensity
      buffer = T
      f = f
    []
  []
  [Boundary]
    [regional]
      type = LBMDirichletBC
      buffer = f
      f_old = fpc
      feq = feq
      velocity = velocity
      rho = T
      value = 1.1
      region_id = 2
      boundary = regional
    []
  []
[]

[Problem]
  type = LatticeBoltzmannProblem
  substeps = 1
  binary_media = binary_media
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
  [density_min]
    type = TensorExtremeValuePostprocessor
    buffer = T
    value_type = MIN
  []
  [densty_max]
    type = TensorExtremeValuePostprocessor
    buffer = T
    value_type = MAX
  []
[]

[Executioner]
  type = Transient
  num_steps = 5
[]

[Outputs]
  file_base = dirichlet_regional
  csv = true
[]
