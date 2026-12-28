# XDMFTensorOutput

!syntax description /TensorOutputs/XDMFTensorOutput

This TensorOutput object writes tensors to an [XDMF](https://www.xdmf.org/) data file set: an
`.xmf` file that describes the grid and the time series, and the raw tensor data. The parameter
[!param](/TensorOutputs/XDMFTensorOutput/enable_hdf5) writes the raw data to an HDF5 file
(compressed with DEFLATE, if the HDF5 library provides it, unless
[!param](/TensorOutputs/XDMFTensorOutput/hdf5_compression) is `false`) instead of one binary file
per data item. The data items are named `var.n` (the HDF5 data set `/var.n`, or the binary file
`<file_base>.var.n.bin`), where `var` is the name of the exported tensor and `n` counts the
outputs written, starting at zero. A buffer with component axes is written as one data item per
component, named `var_x`, `var_y`, `var_z` for up to three components and `var_0`, `var_1`, ...
otherwise. Buffers that are not defined yet are skipped.

Output as cell or node centered data is supported and can be selected per buffer using the
[!param](/TensorOutputs/XDMFTensorOutput/output_mode) parameter (one mode per buffer; all buffers
are cell centered if it is not set). Cell centered output (`CELL`) results in a value per
simulation grid cell (e.g. `N[0] * N[1] * N[2]` entries), while for node centered output (`NODE`)
the cell edge nodes are periodically replicated, resulting in `(N[0]+1) * (N[1]+1) * (N[2]+1)`
exported entries (`NODE` needs a 2D or 3D grid). `OVERSIZED_NODAL` writes a buffer that already
has `N+1` entries per direction as node data, without periodic replication. By default
([!param](/TensorOutputs/XDMFTensorOutput/transpose)) the data is transposed (x and y swapped in
2D, x and z in 3D) to counter an axis swap in the Paraview XDMF reader.

!alert note title=Parallel limitation
When running with more than one MPI rank, this output currently supports only `CELL` mode. Each
rank writes its local data to rank-suffixed files and rank 0 emits the global XDMF collection that
references those blocks.

!alert note title=Asynchronous output
Output is written in a separate thread while the simulation continues. When
[!param](/TensorOutputs/XDMFTensorOutput/enable_hdf5) is set and the HDF5 library is not thread-safe,
the output is written synchronously instead, as its HDF5 calls would otherwise race with other HDF5
users in the process (such as the Exodus output through netCDF). With an HDF5 library that is
not thread-safe, a warning is printed, and more than one `XDMFTensorOutput` object is an error.

## Overview

Writes one or more buffers selected by
[!param](/TensorOutputs/XDMFTensorOutput/buffer) to an XDMF/HDF5 pair suitable for Paraview or
Visit. Enable HDF5 with [!param](/TensorOutputs/XDMFTensorOutput/enable_hdf5) and select cell or
node data with [!param](/TensorOutputs/XDMFTensorOutput/output_mode). With
[!param](/TensorOutputs/XDMFTensorOutput/time_step_interval) set to $n$, only every $n$-th time
step is written; add `FINAL` to [!param](/TensorOutputs/XDMFTensorOutput/execute_on) to also
write the last step when it does not end an interval.

## Example Input File Syntax

!listing examples/lbm/Karman-vortex/cylinder.i block=TensorOutputs/xdmf2

!syntax parameters /TensorOutputs/XDMFTensorOutput

!syntax inputs /TensorOutputs/XDMFTensorOutput

!syntax children /TensorOutputs/XDMFTensorOutput
