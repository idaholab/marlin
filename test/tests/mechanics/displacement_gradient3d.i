# Checks that the rotated finite difference gradient of the nodal displacements reproduces the
# deformation gradient in every cell (including the cells next to MPI rank boundaries).
!include mech3d.i

[TensorComputes]
  [Postprocess]
    [displacement_error]
      type = DisplacementGradientError
      buffer = disp_error
      displacements = disp
      F = F
    []
  []
[]

[TensorOutputs]
  active := ''
[]

[Postprocessors]
  [max_disp_error]
    type = TensorExtremeValuePostprocessor
    buffer = disp_error
    value_type = MAX
    execute_on = 'TIMESTEP_END'
  []
[]

[Outputs]
  csv = true
[]
