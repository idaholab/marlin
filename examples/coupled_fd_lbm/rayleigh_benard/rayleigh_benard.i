# Turbulent Rayleigh-Benard convection at Ra = 1e8 and Pr = 0.71 (air) in a periodic 2D layer of
# aspect ratio 4, heated from below and cooled from above. Plumes erupt from both walls, collide
# and mix the bulk, with thin thermal boundary layers on the walls.
#
# The flow is lattice Boltzmann (D2Q9, Smagorinsky-MRT collision) driven by the Boussinesq
# buoyancy of a finite-difference temperature, which the flow advects (SolverSequence). The
# temperature solve is implicit diffusion with the explicit advection of the flow's velocity as
# its source, in finite-volume flux form with second-order van Leer limited face values
# (UpwindAdvection). Hot bottom wall, cold top wall: half-way bounce-back for the flow, a
# Dirichlet condition on the same faces for T.
#
# Units are lattice units: dx = 1 and a time step of `substeps` lattice time units. The free-fall
# velocity sqrt(g beta dT H) = Uff = 0.1 (beta = 1), so the free-fall time H / Uff is 5120 lattice
# steps and the viscosity follows from Ra = Uff^2 H^2 / (nu alpha): nu = 4.3e-3, tau = 0.513. That
# close to 1/2 the MRT collision keeps the flow stable, and the Smagorinsky term (Cs here is the
# square of the Smagorinsky constant, nu_t = Cs |S| dx^2) adds viscosity only where gradients
# reach the grid scale. The temperature takes no eddy diffusivity.
#
# The temperatures are measured from their mean (T0 = 0): the lattice Boltzmann flow is weakly
# compressible, and the advection's flux form carries a T div(u) term that grows with |T|. The
# run starts from the statistically steady state's structure, a well-mixed bulk at T0 with thin
# thermal boundary layers on the walls (thickness delta, rippled along x with different modes on
# the two walls so that no symmetry survives) and the hydrostatic density of their buoyancy. From
# the conduction profile instead the flow takes ten free-fall times to start.
#
# Nu_bottom and Nu_top are the walls' heat fluxes over the conduction flux; they settle to about
# 26 after some 10 free-fall times (2D simulations give Nu ~ 0.14 Ra^0.29). The advection's Courant
# number max(|u_x| + |u_y|) substeps stays below 1/2, where the limited advection keeps T within
# [TC, TH] (T_min, T_max).
#
# The run takes about an hour on 8 ranks (mpirun -n 8 marlin-opt -i rayleigh_benard.i) and writes
# T every 250 steps (about 7.5 MB each). plot_temperature.py renders a step of the output:
#   python plot_temperature.py rayleigh_benard.xmf -1 temperature.png

Nx = 2048
Ny = 512
# wall temperatures and the reference temperature of the buoyancy
TH = 0.5
TC = -0.5
T0 = 0
Ra = 1e8
Pr = 0.71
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
# thermal boundary layer thickness of the initial state and the amplitude of its ripples
delta = 16
ripple = 0.1

[Domain]
  dim = 2
  nx = ${Nx}
  ny = ${Ny}
  xmax = ${Nx}
  ymax = ${Ny}
  mesh_mode = DUMMY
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
      # thin thermal boundary layers on a well-mixed bulk at T0, their thickness rippled along x
      expression = '${TH} * exp(-y / (${delta} * (1 + ${ripple} * (sin(10*pi*x/${Nx} + 0.3)
                                       + sin(26*pi*x/${Nx} + 1.7) + sin(58*pi*x/${Nx} + 4.1)))))
                  + ${TC} * exp((y - ${Ny}) / (${delta} * (1 + ${ripple} * (sin(14*pi*x/${Nx} + 2.2)
                                       + sin(34*pi*x/${Nx} + 0.6) + sin(74*pi*x/${Nx} + 5.3)))))'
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
      # alpha dt / dx^2 = 0.03: the system is close to the identity, and conjugate gradients with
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
    time_step_interval = 100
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
  num_steps = 100000
  dt = ${substeps}
[]

[Outputs]
  csv = true
  time_step_interval = 50
[]
