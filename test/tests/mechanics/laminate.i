# Laminate with one soft layer, compressed normal to the layers to Fbar = diag(0.9, 1) in a single
# load step. The full Newton step inverts the soft layer (J < 0), so the solve has to reject that
# state and halve the step. The shear modulus of the mechanics solve is supplied by the tests
# (TensorComputes/Solve/root/mech/mu=mu) so that the missing parameter error can be tested as well.

[Domain]
  dim = 2
  nx = 21
  ny = 4
  xmax = 21
  ymax = 4
  mesh_mode = DUMMY
[]

[TensorComputes]
  [Initialize]
    [soft]
      type = ParsedCompute
      buffer = soft
      expression = 'if(x > 10 & x < 11, 0.01, 1)'
      extra_symbols = true
      expand = REAL
    []
    [K]
      type = ParsedCompute
      buffer = K
      expression = 'soft'
      inputs = soft
    []
    [mu]
      type = ParsedCompute
      buffer = mu
      expression = '0.5 * soft'
      inputs = soft
    []
    [Finit]
      type = RankTwoIdentity
      buffer = F
    []
  []

  [Solve]
    [constitutive]
      type = NeoHookeanIsotropic
      buffer = stress
      F = Fnew
      K = K
      mu = mu
    []

    [root]
      [applied_strain]
        type = MacroscopicShearTensor
        buffer = applied_strain
        deformation_rate = '-0.1 0 0 0'
      []
      [mech]
        type = FFTMechanics
        buffer = Fnew
        F = F
        K = K
        constitutive_model = constitutive
        stress = stress
        applied_macroscopic_strain = applied_strain
        nl_rel_tol = 1e-8
        verbose = true
      []
    []
  []
[]

[TensorSolver]
  type = ForwardEulerSolver
  root_compute = root
  forward_buffer = F
  forward_buffer_new = Fnew
[]

[TensorOutputs]
  [out]
    type = XDMFTensorOutput
    file_base = laminate
    buffer = 'F stress'
    output_mode = 'CELL CELL'
    enable_hdf5 = true
    execute_on = 'TIMESTEP_END'
  []
[]

[Executioner]
  type = Transient
  # the load is evaluated at the old time, so the first step is unloaded
  num_steps = 2
  dt = 1
[]
