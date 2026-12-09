# diffusion.i with its Laplacian inside a JIT traced ComputeGroup. The Laplacian reads ghost
# layers of u, so the group runs it on its own after the halo exchange (a trace does not replay
# the exchange) and traces the pointwise compute after it. Same result as diffusion.i.

[Domain]
  dim = 2
  nx = 80
  ny = 60
  parallel_mode = REAL_SPACE
  periodic_directions = 'X Y'
  xmin = -1
  ymin = -1
  xmax = 1
  ymax = 1
[]

[TensorComputes]
  [Initialize]
    [u_ic]
      type = ParsedCompute
      buffer = u
      expression = 'exp((-x^2-y^2)*100)'
      extra_symbols = true
    []
  []
  [Solve]
    [rhs]
      type = ComputeGroup
      computes = 'lap rate'
      enable_jit = true
    []
    [lap]
      type = CentralLaplacian
      input = u
      buffer = dudt
    []
    # pointwise (traced), not read by the solver
    [rate]
      type = TimeDerivativeOperator
      input = dudt
      buffer = dudt_rate
    []
  []
[]

[TensorSolver]
  type = RealSpaceForwardEuler
  buffer = u
  time_derivative = dudt
  root_compute = rhs
  substeps = 100
[]

[Postprocessors]
  [max_u]
    type = TensorExtremeValuePostprocessor
    buffer = u
    value_type = MAX
    execute_on = 'INITIAL TIMESTEP_END'
  []
  [U]
    type = TensorIntegralPostprocessor
    buffer = u
    execute_on = 'INITIAL TIMESTEP_END'
  []
[]

[Executioner]
  type = Transient
  dt = 1e-2
  num_steps = 100
[]

[Outputs]
  file_base = diffusion_out
  [out]
    type = CSV
  []
[]
