[TensorBuffers]
  # Density distribution functions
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
  # Temperature distribution functions
  [g]
    type = PlainTensorBuffer
    value_dimensions = Q
  []
  [geq]
    type = PlainTensorBuffer
    value_dimensions = Q
  []
  [gpc]
    type = PlainTensorBuffer
    value_dimensions = Q
  []
  # Fluid macroscopic variables: density and velocity
  [density]
    type = PlainTensorBuffer
  []
  [velocity]
    type = PlainTensorBuffer
    value_dimensions = dim
  []
  # Temperature macroscpic variables: temperature and 'velocity'
  [T]
    type = PlainTensorBuffer
  []
  # Forces
  [F]
    type = PlainTensorBuffer
    value_dimensions = dim
  []
[]
