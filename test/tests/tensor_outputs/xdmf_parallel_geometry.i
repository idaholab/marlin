# The slabs of this domain start at multiples of h = 1/96, a spacing that is not exactly
# representable with six significant digits. The cell offset of every rank's subgrid has to be
# recoverable from the origin and spacing written to the XMF file.

[Domain]
  dim = 2
  nx = 4
  ny = 96
  xmax = 1
  ymax = 1
  mesh_mode = DUMMY
  parallel_mode = FFT_SLAB
[]

[TensorComputes]
  [Initialize]
    [c]
      type = ParsedCompute
      buffer = c
      extra_symbols = true
      expression = 'sin(2*pi*x) + cos(2*pi*y)'
      expand = REAL
    []
  []
[]

[Problem]
  type = TensorProblem
[]

[Executioner]
  type = Transient
  num_steps = 1
[]

[TensorOutputs]
  [xdmf]
    type = XDMFTensorOutput
    buffer = 'c'
    file_base = xdmf_parallel_geometry
    output_mode = 'CELL'
    enable_hdf5 = true
  []
[]
