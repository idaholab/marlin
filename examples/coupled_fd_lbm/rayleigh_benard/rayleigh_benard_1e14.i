# Experiment: turbulent Rayleigh-Benard convection at Ra = 1e14 and Pr = 1 on 11520 x 6480 cells
# (74.6 million), a periodic 2D layer of aspect ratio 16:9, with the model of
# rayleigh_benard_1e11.i. Whether it stays stable is what this input tests: if it does not, Ra is
# halved (5e13, then 2.5e13).
#
# The flow is lattice Boltzmann (D2Q9, Smagorinsky-MRT collision) driven by the Boussinesq
# buoyancy of a finite-difference temperature, which the flow advects (SolverSequence). The
# temperature solve is implicit diffusion with the explicit advection of the flow's velocity as
# its source, in finite-volume flux form with second-order van Leer limited face values
# (UpwindAdvection). Hot bottom wall, cold top wall: half-way bounce-back for the flow, a
# Dirichlet condition on the same faces for T. The temperatures are measured from their mean
# (T0 = 0).
#
# Units are lattice units: dx = 1 and a time step of `substeps` lattice time units. The free-fall
# velocity sqrt(g beta dT H) = Uff = 0.1 (beta = 1). The viscosity follows from
# Ra = Uff^2 H^2 / (nu alpha): nu = alpha = 6.5e-5, tau = 0.50019, much closer to 1/2 than the
# 0.504 of rayleigh_benard_1e11.i. The free-fall Reynolds number sqrt(Ra / Pr) is 1e7 and the
# free-fall time H / Uff 64800 lattice steps (12960 steps).
#
# Resolution, with Nu ~ 0.138 Ra^0.285 ~ 1350 for 2D convection (extrapolated):
#  - the thermal boundary layers, H / (2 Nu), are about 2.4 cells thick;
#  - the Kolmogorov scale H Pr^1/2 / (Ra (Nu - 1))^1/4 is about 0.34 cells, and so is the thermal
#    (Corrsin) scale at Pr = 1.
# The flow is under-resolved: the Smagorinsky term carries the scales below the grid. The
# temperature takes no eddy diffusivity; the van Leer limiter's first-order fallback at the
# extremes of T is its only smoothing.
#
# The run starts from the structure of the developed state, as rayleigh_benard_1e11.i does: a
# well-mixed bulk at T0 with thermal boundary layers of local Rayleigh number Ra_delta = 1500,
# here about 2 cells thick, rippled and seeded with a pseudo-random part per column.
#
# device_names = cpu here; on GPUs set Domain/device_names=cuda and bind one GPU to each rank.
# The output, T every 200 steps (1000 lattice steps, 65 per free-fall time), is 0.6 GB per step
# in double precision; set TensorOutputs/xdmf/file_base to put it on a scratch file system.

Nx = 11520
Ny = 6480
# wall temperatures and the reference temperature of the buoyancy
TH = 0.5
TC = -0.5
T0 = 0
Ra = 1e14
Pr = 1
# free-fall velocity (lattice units), viscosity, relaxation time, diffusivity and gravity
Uff = 0.1
nu = ${fparse Uff * Ny / sqrt(Ra / Pr)}
tau = ${fparse 3 * nu + 0.5}
alpha = ${fparse nu / Pr}
g = ${fparse Uff^2 / ((TH - TC) * Ny)}
# square of the Smagorinsky constant
Cs = 0.01
# lattice time units per temperature step
substeps = 5
# local Rayleigh number and thickness of the initial thermal boundary layers, and the amplitude
# of the long ripples and of the pseudo-random part of their thickness
Ra_delta = 1500
delta = ${fparse Ny * (2 * Ra_delta / Ra)^(1 / 3)}
ripple = 0.1
noise = 0.05

[Domain]
  dim = 2
  nx = ${Nx}
  ny = ${Ny}
  xmax = ${Nx}
  ymax = ${Ny}
  parallel_mode = REAL_SPACE
  periodic_directions = 'X'
  device_names = cpu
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
  [F]
    type = PlainTensorBuffer
    value_dimensions = dim
  []
  [T]
  []
  [dTdt]
  []
  [diffusion]
  []
  [adv]
  []
  [bottom_flux]
  []
  [top_flux]
  []
[]

[TensorComputes]
  [Initialize]
    [density]
      type = ParsedCompute
      buffer = density
      # hydrostatic: c_s^2 drho/dy = g (T - T0) with c_s^2 = 1/3
      expression = '1 - 1.5 * ${g} * ${delta} * (exp(-y / ${delta}) + exp((y - ${Ny}) / ${delta}))
                    + 3 * ${g} * ${delta}^2 / ${Ny}'
      extra_symbols = true
    []
    [velocity]
      type = ConstantTensor
      buffer = velocity
      values = '0 0'
    []
    [temperature]
      type = ParsedCompute
      buffer = T
      # thin thermal boundary layers on a well-mixed bulk at T0, their thickness rippled along x;
      # frac(sin(a x) b) - 1/2 is a pseudo-random number in [-1/2, 1/2) per column
      expression = '${TH} * exp(-y / (${delta} * (1 + ${ripple} * (sin(10*pi*x/${Nx} + 0.3)
                         + sin(26*pi*x/${Nx} + 1.7) + sin(58*pi*x/${Nx} + 4.1))
                         + ${noise} * (sin(12.9898 * x) * 43758.5453
                                       - floor(sin(12.9898 * x) * 43758.5453) - 0.5))))
                  + ${TC} * exp((y - ${Ny}) / (${delta} * (1 + ${ripple} * (sin(14*pi*x/${Nx} + 2.2)
                         + sin(34*pi*x/${Nx} + 0.6) + sin(74*pi*x/${Nx} + 5.3))
                         + ${noise} * (sin(78.233 * x + 4.7) * 43758.5453
                                       - floor(sin(78.233 * x + 4.7) * 43758.5453) - 0.5))))'
      extra_symbols = true
    []
    [feq0]
      type = LBMEquilibrium
      buffer = feq
      bulk = density
      velocity = velocity
    []
    [f0]
      type = LBMEquilibrium
      buffer = f
      bulk = density
      velocity = velocity
    []
    [fpc0]
      type = LBMEquilibrium
      buffer = fpc
      bulk = density
      velocity = velocity
    []
  []
  [Solve]
    # the flow, one lattice time unit
    [flow]
      type = ComputeGroup
      computes = 'fluid_density fluid_velocity buoyancy equilibrium collision apply_forces'
    []
    [fluid_density]
      type = LBMComputeDensity
      buffer = density
      f = f
    []
    [fluid_velocity]
      type = LBMComputeVelocity
      buffer = velocity
      f = f
      rho = density
      forces = F
      enable_forces = true
    []
    [buoyancy]
      type = LBMComputeForces
      buffer = F
      rho0 = 1
      temperature = T
      T0 = ${T0}
      enable_buoyancy = true
      gravity = ${g}
    []
    [equilibrium]
      type = LBMEquilibrium
      buffer = feq
      bulk = density
      velocity = velocity
    []
    [collision]
      type = LBMSmagorinskyMRTCollision
      buffer = fpc
      f = f
      feq = feq
      tau0 = ${tau}
      Cs = ${Cs}
    []
    [apply_forces]
      type = LBMApplyForces
      buffer = fpc
      velocity = velocity
      rho = density
      forces = F
      tau0 = ${tau}
    []
    # the temperature: dT/dt - alpha lap(T) = -div(u T)
    [dTdt_compute]
      type = TimeDerivativeOperator
      buffer = dTdt
      input = T
    []
    [diffusion_compute]
      type = CentralLaplacian
      buffer = diffusion
      input = T
      factor = ${fparse -alpha}
    []
    [adv_compute]
      type = UpwindAdvection
      buffer = adv
      input = T
      velocity = velocity
      limiter = van_leer
    []
  []
  [Postprocess]
    # the walls' heat fluxes, 2 |T_wall - T| / dy from the cell row next to each wall, on that row
    [bottom_flux_compute]
      type = ParsedCompute
      buffer = bottom_flux
      expression = 'if(y < 1, 2 * (${TH} - T), 0)'
      inputs = T
      extra_symbols = true
    []
    [top_flux_compute]
      type = ParsedCompute
      buffer = top_flux
      expression = 'if(y > ${fparse Ny - 1}, 2 * (T - ${TC}), 0)'
      inputs = T
      extra_symbols = true
    []
  []
  [BCs]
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
    [T_top]
      type = TensorDirichletBC
      buffer = T
      boundary = top
      value = ${TC}
    []
    [T_bottom]
      type = TensorDirichletBC
      buffer = T
      boundary = bottom
      value = ${TH}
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
      operators = 'dTdt_compute diffusion_compute'
      source = adv
      root_compute = adv_compute
      # alpha dt / dx^2 = 3e-4: the system is close to the identity, and conjugate gradients with
      # a Jacobi preconditioner converge in a few iterations
      linear_solver = TORCH_PCG
    []
  []
[]

[Problem]
  type = TensorProblem
[]

[TensorOutputs]
  [xdmf]
    type = XDMFTensorOutput
    buffer = T
    output_mode = Cell
    enable_hdf5 = true
    time_step_interval = 200
  []
[]

[Postprocessors]
  [bottom_avg]
    type = TensorAveragePostprocessor
    buffer = bottom_flux
    outputs = none
  []
  [top_avg]
    type = TensorAveragePostprocessor
    buffer = top_flux
    outputs = none
  []
  # the row is 1 of Ny, and alpha (TH - TC) / H the conduction flux
  [Nu_bottom]
    type = ParsedPostprocessor
    expression = 'bottom_avg * ${Ny} * ${Ny} / ${fparse TH - TC}'
    pp_names = bottom_avg
  []
  [Nu_top]
    type = ParsedPostprocessor
    expression = 'top_avg * ${Ny} * ${Ny} / ${fparse TH - TC}'
    pp_names = top_avg
  []
  [u_max]
    type = TensorExtremeValuePostprocessor
    buffer = velocity
    value_type = MAX
  []
  [T_max]
    type = TensorExtremeValuePostprocessor
    buffer = T
    value_type = MAX
  []
  [T_min]
    type = TensorExtremeValuePostprocessor
    buffer = T
    value_type = MIN
  []
[]

[Executioner]
  type = Transient
  num_steps = 1000000
  dt = ${substeps}
[]

[Outputs]
  csv = true
  time_step_interval = 200
[]
