# Mechanics solver benchmark: circular inclusion in a matrix, 10% macroscopic shear in one step.
#
# Compare the solver variants with e.g.
#   marlin-opt -i inclusion.i --compute-device cpu
#   marlin-opt -i inclusion.i --compute-device cpu gradient_operator=FOURIER
#   marlin-opt -i inclusion.i --compute-device cpu preconditioner=NONE   (projection scheme)
#   marlin-opt -i inclusion.i --compute-device cpu model=NeoHookeanIsotropic
# and vary `n` and `contrast` (inclusion/matrix stiffness ratio; < 1 for soft inclusions).
# The verbose output lists the cumulative number of linear iterations per Newton iteration.

n = 63
contrast = 100
preconditioner = REFERENCE_MATERIAL
gradient_operator = ROTATED
nl_rel_tol = 1e-8
shear = 0.1
model = HyperElasticIsotropic # or NeoHookeanIsotropic

[Domain]
  dim = 2
  nx = ${n}
  ny = ${n}
  xmax = ${fparse 2*pi}
  ymax = ${fparse 2*pi}
  mesh_mode = DUMMY
[]

[TensorComputes]
  [Initialize]
    [phase]
      type = ParsedCompute
      # x and y are cell center coordinates
      expression = 'if((x-pi)^2+(y-pi)^2 < (pi/2)^2, 1, 0)'
      extra_symbols = true
      buffer = phase
    []
    [K]
      type = ParsedCompute
      buffer = K
      expression = '(1-phase)*Ka + phase*Ka*${contrast}'
      inputs = phase
      constant_names = 'Ka'
      constant_expressions = '1'
    []
    [mu]
      type = ParsedCompute
      buffer = mu
      expression = '(1-phase)*mua + phase*mua*${contrast}'
      inputs = phase
      constant_names = 'mua'
      constant_expressions = '0.5'
    []
    [Finit]
      type = RankTwoIdentity
      buffer = F
    []
  []

  [Solve]
    [hyper_elasticity]
      type = ${model}
      buffer = stress
      F = Fnew
      K = K
      mu = mu
    []

    [root]
      [applied_strain]
        type = MacroscopicShearTensor
        buffer = applied_strain
      []
      [mech]
        type = FFTMechanics
        buffer = Fnew
        F = F
        K = K
        mu = mu
        l_tol = 1e-2
        l_max_its = 3000
        nl_rel_tol = ${nl_rel_tol}
        nl_abs_tol = 1e-14
        nl_max_its = 30
        constitutive_model = hyper_elasticity
        stress = stress
        applied_macroscopic_strain = applied_strain
        preconditioner = ${preconditioner}
        gradient_operator = ${gradient_operator}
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

[Executioner]
  type = Transient
  # the applied shear lags one step behind (it is evaluated at the old time), step 1 is unloaded
  num_steps = 2
  dt = ${shear}
[]
