# Conjugate heat transfer between counter-flowing streams: a 2D channel split along its length by
# a thick conducting wall. Hot fluid enters on the left and runs along the top channel; cold fluid
# enters on the right and runs back along the bottom channel. Heat conducts from the hot stream
# through the wall into the cold one, so the hot stream leaves cooler and the cold one warmer.
#
# The flow is lattice Boltzmann (D2Q9, BGK) in lattice units, at a low Reynolds number U H / nu
# = 3.6: a Zou-He velocity inlet and density outlet on the face cells of each channel
# (face_region), bounce-back on the outer walls and on the divider. The temperature is an implicit
# finite-difference solve over the whole grid, fluid and wall alike (SolverSequence): conduction
# div(k grad T) with a conductivity ten times higher in the wall (CentralDivGrad, harmonic mean on
# the faces between them), and the explicit upwind advection of the flow's velocity in the fluid
# (UpwindAdvection: no flux into the wall). On each inlet face T is the inflow temperature; on
# each outlet face T has a zero gradient (the face value is the boundary cell's own).
#
# Media: 1 the top (hot) channel, 2 the bottom (cold) channel, 0 the wall.

Nx = 120
# channel height and wall thickness (cells)
H = 18
W = 5
Ny = ${fparse 2 * H + W}
# mean inlet velocity and the flow's relaxation time (nu = (tau - 1/2) / 3 = 0.1)
U = 0.02
tau = 0.8
# inflow temperatures, the fluid's thermal diffusivity (Pe = U H / alpha = 36) and the wall's
# conductivity relative to the fluid's
T_hot = 1
T_cold = 0
alpha = 0.01
k_wall = 10
# lattice time units per time step; the advection's Courant number is max(u) substeps = 0.31
substeps = 10

[Domain]
  dim = 2
  nx = ${Nx}
  ny = ${Ny}
  xmax = ${Nx}
  ymax = ${Ny}
  mesh_mode = DUMMY
  parallel_mode = REAL_SPACE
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
  [density]
  []
  [velocity]
    type = PlainTensorBuffer
    value_dimensions = dim
  []
  [media]
    type = PlainTensorBuffer
    dtype = int
  []
  # temperature, its conductivity, the terms of its solve, and its values on the x faces
  [T]
  []
  [k]
  []
  [dTdt]
  []
  [conduction]
  []
  [advection]
  []
  [T_left]
  []
  [T_right]
  []
  [hot_out]
  []
  [cold_out]
  []
[]

[TensorComputes]
  [Initialize]
    [media_ic]
      type = ParsedCompute
      buffer = media
      # 2: bottom channel, 0: the wall, 1: top channel
      expression = 'if(y < ${H}, 2, if(y < ${fparse H + W}, 0, 1))'
      extra_symbols = true
      is_integer = true
    []
    [T_ic]
      type = ConstantTensor
      buffer = T
      # the mean of the inflow temperatures
      values = ${fparse (T_hot + T_cold) / 2}
    []
    [k_ic]
      type = ParsedCompute
      buffer = k
      expression = 'if(media > 0, ${alpha}, ${fparse k_wall * alpha})'
      inputs = media
    []
    [density_ic]
      type = ConstantTensor
      buffer = density
      values = 1
    []
    [velocity_ic]
      type = ConstantTensor
      buffer = velocity
      values = '0 0'
    []
    [feq_ic]
      type = LBMEquilibrium
      buffer = feq
      bulk = density
      velocity = velocity
    []
    [f_ic]
      type = LBMEquilibrium
      buffer = f
      bulk = density
      velocity = velocity
    []
    [fpc_ic]
      type = LBMEquilibrium
      buffer = fpc
      bulk = density
      velocity = velocity
    []
  []
  [Solve]
    [density_compute]
      type = LBMComputeDensity
      buffer = density
      f = f
    []
    [velocity_compute]
      type = LBMComputeVelocity
      buffer = velocity
      f = f
      rho = density
    []
    [equilibrium]
      type = LBMEquilibrium
      buffer = feq
      bulk = density
      velocity = velocity
    []
    [collision]
      type = LBMBGKCollision
      buffer = fpc
      f = f
      feq = feq
      tau0 = ${tau}
    []
    [flow]
      type = ComputeGroup
      computes = 'density_compute velocity_compute equilibrium collision'
    []

    # the temperature: the inflow temperature on each inlet's face cells, and the boundary cell's
    # own value (a zero gradient) on each outlet's
    [T_left_compute]
      type = ParsedCompute
      buffer = T_left
      expression = 'if(y > ${fparse H + W}, ${T_hot}, T)'
      inputs = T
      extra_symbols = true
    []
    [T_right_compute]
      type = ParsedCompute
      buffer = T_right
      expression = 'if(y < ${H}, ${T_cold}, T)'
      inputs = T
      extra_symbols = true
    []
    [dTdt_compute]
      type = TimeDerivativeOperator
      buffer = dTdt
      input = T
    []
    [conduction_compute]
      type = CentralDivGrad
      buffer = conduction
      input = T
      coefficient = k
      factor = -1
    []
    [advection_compute]
      type = UpwindAdvection
      buffer = advection
      input = T
      velocity = velocity
      open_boundaries = 'left right'
    []
    [heat]
      type = ComputeGroup
      computes = 'T_left_compute T_right_compute advection_compute'
    []
  []
  [Postprocess]
    # the outlet temperature of each stream, on the last cell column of its channel (one of Nx
    # columns, H of the Ny rows)
    [hot_out_compute]
      type = ParsedCompute
      buffer = hot_out
      expression = 'if(x > ${fparse Nx - 1} & y > ${fparse H + W}, T, 0)'
      inputs = T
      extra_symbols = true
    []
    [cold_out_compute]
      type = ParsedCompute
      buffer = cold_out
      expression = 'if(x < 1 & y < ${H}, T, 0)'
      inputs = T
      extra_symbols = true
    []
  []
  [BCs]
    [walls]
      type = LBMBounceBack
      buffer = f
      f_old = fpc
      boundary = wall
    []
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
    [hot_inlet]
      type = LBMZouHeVelocityBC
      buffer = f
      f = f
      value = ${U}
      boundary = left
      face_region = 1
    []
    [hot_outlet]
      type = LBMZouHeDensityBC
      buffer = f
      f = f
      value = 1
      boundary = right
      face_region = 1
    []
    [cold_inlet]
      type = LBMZouHeVelocityBC
      buffer = f
      f = f
      value = ${fparse -U}
      boundary = right
      face_region = 2
    []
    [cold_outlet]
      type = LBMZouHeDensityBC
      buffer = f
      f = f
      value = 1
      boundary = left
      face_region = 2
    []
    [T_left_bc]
      type = TensorDirichletBC
      buffer = T
      boundary = left
      value_buffer = T_left
    []
    [T_right_bc]
      type = TensorDirichletBC
      buffer = T
      boundary = right
      value_buffer = T_right
    []
    # the outer walls are insulated
    [T_top_bc]
      type = TensorNeumannBC
      buffer = T
      boundary = top
    []
    [T_bottom_bc]
      type = TensorNeumannBC
      buffer = T
      boundary = bottom
    []
  []
[]

[TensorSolver]
  type = SolverSequence
  solvers = 'flow heat'
  [Solvers]
    [flow]
      type = LBMSolver
      buffer = f
      f_old = fpc
      root_compute = flow
      substeps = ${substeps}
    []
    [heat]
      type = ImplicitFDSolver
      buffer = T
      operators = 'dTdt_compute conduction_compute'
      source = advection
      root_compute = heat
    []
  []
[]

[Problem]
  type = TensorProblem
  binary_media = media
[]

[TensorOutputs]
  [xdmf]
    type = XDMFTensorOutput
    buffer = 'T velocity media'
    output_mode = 'Cell Cell Cell'
    enable_hdf5 = true
  []
[]

[Postprocessors]
  [hot_out_sum]
    type = TensorAveragePostprocessor
    buffer = hot_out
    outputs = none
  []
  [cold_out_sum]
    type = TensorAveragePostprocessor
    buffer = cold_out
    outputs = none
  []
  # mean outlet temperatures of the two streams
  [T_hot_out]
    type = ParsedPostprocessor
    expression = 'hot_out_sum * ${fparse Nx * Ny / H}'
    pp_names = hot_out_sum
  []
  [T_cold_out]
    type = ParsedPostprocessor
    expression = 'cold_out_sum * ${fparse Nx * Ny / H}'
    pp_names = cold_out_sum
  []
  # the share of the largest possible temperature change the hot stream undergoes
  [effectiveness]
    type = ParsedPostprocessor
    expression = '(${T_hot} - T_hot_out) / ${fparse T_hot - T_cold}'
    pp_names = T_hot_out
  []
[]

[Executioner]
  type = Transient
  dt = ${substeps}
  num_steps = 3000
[]

[Outputs]
  csv = true
  time_step_interval = 100
[]
