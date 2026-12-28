# RandomTensor

!syntax description /TensorComputes/Solve/RandomTensor

Fill a scalar tensor with uniformly distributed random values ranging from
[!param](/TensorComputes/Solve/RandomTensor/min) (inclusive) to
[!param](/TensorComputes/Solve/RandomTensor/max) (exclusive).

With [!param](/TensorComputes/Solve/RandomTensor/seed) set, the global torch random number
generator is seeded with it every time the compute runs, which makes the values reproducible.
With [!param](/TensorComputes/Solve/RandomTensor/generate_on_cpu) `= true` (the default) the values
are drawn on the CPU and then moved to the compute device, which keeps a seeded run reproducible
across devices.

## Example Input File Syntax

!listing test/tests/tensor_compute/pfc_fcc.i block=TensorComputes/Initialize/psi

!syntax parameters /TensorComputes/Solve/RandomTensor

!syntax inputs /TensorComputes/Solve/RandomTensor

!syntax children /TensorComputes/Solve/RandomTensor
