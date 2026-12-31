# Conjugate heat transfer between counter-flowing streams (a small
# examples/coupled_fd_lbm/conjugate_heat/counterflow.i): a lattice Boltzmann flow in two channels
# split by a conducting wall, hot fluid entering on the left in the top channel and cold fluid on
# the right in the bottom one (Zou-He inlets and outlets on the face cells of each channel,
# face_region), and an implicit finite-difference temperature over fluid and wall: conduction with a
# ten times higher conductivity in the wall, and the upwind advection of the flow's velocity in the
# fluid.
#
# At the steady state (from about 9000 lattice time units) the hot stream leaves cooler and the
# cold one warmer, T_hot_out = 0.597 and T_cold_out = 0.227, by the heat the wall passes between
# them: what the hot stream loses the cold one gains. heat_balance, the relative difference of the
# two, is -4.0%: the axial conduction through the inlet and outlet faces, which halves with alpha
# (-2.1% at alpha = 0.005). T_max = 1.07 exceeds T_hot in the inlet's corner cells next to the
# outer wall, where the uniform Zou-He inlet velocity meets the no-slip wall and the upwind fluxes
# of the locally compressing flow pile up heat.

Nx = 40
# channel height and wall thickness (cells)
H = 6
W = 3
Ny = ${fparse 2 * H + W}
# mean inlet velocity and the flow's relaxation time (nu = (tau - 1/2) / 3 = 0.1)
U = 0.04
tau = 0.8
# inflow temperatures, the fluid's thermal diffusivity (Pe = U H / alpha = 24) and the wall's
# conductivity relative to the fluid's
T_hot = 1
T_cold = 0
alpha = 0.01
k_wall = 10
# lattice time units per time step; the advection's Courant number is max(u) substeps = 0.6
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
  [ux]
  []
  [hot_in_flux]
  []
  [hot_out_flux]
  []
  [hot_out_flow]
  []
  [cold_in_flux]
  []
  [cold_out_flux]
  []
  [cold_out_flow]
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
    # the advected heat u_x T and the flow u_x through the inlet and outlet cell columns of each
    # channel (zero elsewhere)
    [ux_compute]
      type = SelectComponent
      buffer = ux
      input = velocity
      component = 0
    []
    [hot_in_flux_compute]
      type = ParsedCompute
      buffer = hot_in_flux
      expression = 'if(x < 1 & y > ${fparse H + W}, ux * T, 0)'
      inputs = 'ux T'
      extra_symbols = true
    []
    [hot_out_flux_compute]
      type = ParsedCompute
      buffer = hot_out_flux
      expression = 'if(x > ${fparse Nx - 1} & y > ${fparse H + W}, ux * T, 0)'
      inputs = 'ux T'
      extra_symbols = true
    []
    [hot_out_flow_compute]
      type = ParsedCompute
      buffer = hot_out_flow
      expression = 'if(x > ${fparse Nx - 1} & y > ${fparse H + W}, ux, 0)'
      inputs = ux
      extra_symbols = true
    []
    [cold_in_flux_compute]
      type = ParsedCompute
      buffer = cold_in_flux
      expression = 'if(x > ${fparse Nx - 1} & y < ${H}, ux * T, 0)'
      inputs = 'ux T'
      extra_symbols = true
    []
    [cold_out_flux_compute]
      type = ParsedCompute
      buffer = cold_out_flux
      expression = 'if(x < 1 & y < ${H}, ux * T, 0)'
      inputs = 'ux T'
      extra_symbols = true
    []
    [cold_out_flow_compute]
      type = ParsedCompute
      buffer = cold_out_flow
      expression = 'if(x < 1 & y < ${H}, ux, 0)'
      inputs = ux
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

[Postprocessors]
  [hot_in]
    type = TensorIntegralPostprocessor
    buffer = hot_in_flux
    outputs = none
  []
  [hot_out]
    type = TensorIntegralPostprocessor
    buffer = hot_out_flux
    outputs = none
  []
  [hot_flow]
    type = TensorIntegralPostprocessor
    buffer = hot_out_flow
    outputs = none
  []
  [cold_in]
    type = TensorIntegralPostprocessor
    buffer = cold_in_flux
    outputs = none
  []
  [cold_out]
    type = TensorIntegralPostprocessor
    buffer = cold_out_flux
    outputs = none
  []
  [cold_flow]
    type = TensorIntegralPostprocessor
    buffer = cold_out_flow
    outputs = none
  []
  # the bulk (flow-weighted) outlet temperatures of the two streams
  [T_hot_out]
    type = ParsedPostprocessor
    expression = 'hot_out / hot_flow'
    pp_names = 'hot_out hot_flow'
  []
  [T_cold_out]
    type = ParsedPostprocessor
    expression = 'cold_out / cold_flow'
    pp_names = 'cold_out cold_flow'
  []
  # the heat the hot stream loses and the cold one gains (its flow runs along -x), relative
  [heat_balance]
    type = ParsedPostprocessor
    expression = 'if(hot_in > 0, ((hot_in - hot_out) - (cold_in - cold_out)) / (hot_in - hot_out), 0)'
    pp_names = 'hot_in hot_out cold_in cold_out'
  []
  [T_max]
    type = TensorExtremeValuePostprocessor
    buffer = T
    value_type = MAX
  []
[]

[Executioner]
  type = Transient
  dt = ${substeps}
  num_steps = 900
[]

[Outputs]
  csv = true
  time_step_interval = 100
[]
