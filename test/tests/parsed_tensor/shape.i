#
# ParsedCompute always produces a buffer with the full cell shape of its space:
#  - constant expressions are expanded to the real or reciprocal space grid (expand)
#  - with inputs, the space is inferred from the inputs' leading (cell) dimensions,
#    and trailing value dimensions (here a rank two tensor) are kept
#
# The averages divide the sum by the number of entries of the buffer, so a
# tensor missing cell or value dimensions gives a different value:
#   int_two   = 2 * area (12)                            = 24
#   avg_two_k = 2, avg_six_k = 6 (reciprocal grid, inferred from two_k)
#   avg_eye2  = 2 * trace(I) / dim^2 = 2 * 2 / 4          = 1
#   (a missing value dimension would give 2, a broadcast cell dimension 1/16)
#   int_eye2  = avg_eye2 * area                          = 12
#

[Domain]
  dim = 2
  nx = 16
  ny = 12
  xmax = 4
  ymax = 3
  mesh_mode = DUMMY
[]

[TensorComputes]
  [Initialize]
    # constant, real space
    [two]
      type = ParsedCompute
      buffer = two
      expression = 2
      expand = REAL
    []
    # constant, reciprocal space
    [two_k]
      type = ParsedCompute
      buffer = two_k
      expression = 2
      expand = RECIPROCAL
    []
    # reciprocal space inferred from the input
    [six_k]
      type = ParsedCompute
      buffer = six_k
      expression = '3*two_k'
      inputs = two_k
    []
    # rank two identity field [nx, ny, 2, 2]
    [eye]
      type = RankTwoIdentity
      buffer = eye
    []
    # value dimensions of the input are kept, real space inferred
    [eye2]
      type = ParsedCompute
      buffer = eye2
      expression = '2*eye'
      inputs = eye
    []
  []
[]

[Problem]
  type = TensorProblem
[]

[Postprocessors]
  [int_two]
    type = TensorIntegralPostprocessor
    buffer = two
  []
  [avg_two_k]
    type = TensorAveragePostprocessor
    buffer = two_k
  []
  [avg_six_k]
    type = TensorAveragePostprocessor
    buffer = six_k
  []
  [int_eye2]
    type = TensorIntegralPostprocessor
    buffer = eye2
  []
  [avg_eye2]
    type = TensorAveragePostprocessor
    buffer = eye2
  []
[]

[Executioner]
  type = Transient
  num_steps = 1
[]

[Outputs]
  csv = true
[]
