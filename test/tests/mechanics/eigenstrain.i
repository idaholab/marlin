# Quasistatic small strain elasticity with a dilatational eigenstrain e0*c*I in a homogeneous
# isotropic medium. For the laminate c = c0 + a*cos(x) the analytic solution is
#   u_x     = (3*lambda + 2*mu)/(lambda + 2*mu) * e0 * a * sin(x)
#   mu_mech = e0^2 * ((9*lambda + 6*mu)*c - (3*lambda + 2*mu)^2/(lambda + 2*mu) * (c - c0))
# With lambda = 100, mu = 50, e0 = 0.02, c0 = 0.5, a = 0.2 this gives u_x = 0.008*sin(x) and
# mu_mech = 0.24 + 0.032*cos(x).

[Domain]
  dim = 3
  nx = 16
  ny = 4
  nz = 4
  xmax = ${fparse 2*pi}
  ymax = ${fparse 2*pi}
  zmax = ${fparse 2*pi}
  mesh_mode = DUMMY
[]

[TensorBuffers]
  [disp_x]
  []
  [disp_y]
  []
  [disp_z]
  []
[]

[TensorComputes]
  [Initialize]
    [c]
      type = ParsedCompute
      buffer = c
      expression = '0.5+0.2*cos(x)'
      expand = REAL
      extra_symbols = true
    []
  []

  [Solve]
    [cbar]
      type = ForwardFFT
      buffer = cbar
      input = c
    []
    [qsmech]
      type = FFTQuasistaticElasticity
      displacements = 'disp_x disp_y disp_z'
      cbar = cbar
      lambda = 100
      mu = 50
      e0 = 0.02
    []
    [mumechbar]
      type = FFTElasticChemicalPotential
      buffer = mumechbar
      cbar = cbar
      displacements = 'disp_x disp_y disp_z'
      lambda = 100
      mu = 50
      e0 = 0.02
    []
    [mumech]
      type = InverseFFT
      buffer = mumech
      input = mumechbar
    []
    [root]
      type = ComputeGroup
      computes = 'cbar qsmech mumechbar mumech'
    []
  []
[]

[TensorSolver]
  # nothing is integrated in time, the solver only evaluates the root compute
  type = ForwardEulerSolver
  root_compute = root
[]

[TensorOutputs]
  [xdmf]
    type = XDMFTensorOutput
    file_base = eigenstrain
    buffer = 'c disp_x mumech'
    output_mode = 'CELL CELL CELL'
    enable_hdf5 = true
    execute_on = 'TIMESTEP_END'
  []
[]

[Problem]
  type = TensorProblem
[]

[Executioner]
  type = Transient
  num_steps = 1
  dt = 1
[]
