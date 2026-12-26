# ComputeDisplacements

!syntax description /TensorComputes/Solve/ComputeDisplacements

Integrates a cell centered deformation gradient tensor $\mathbf{F}$ to obtain the displacement
vector at the cell corners (nodes). The output buffer has one more node than cells in every
direction (use the `OVERSIZED_NODAL` output mode).

The compute first calculates the average deformation gradient tensor $\mathbf{F_{box}}$, which
encodes the affine displacement $\vec u_{aff} = (\mathbf{F_{box}} - \mathbf{I}) \cdot \vec x$. Then
it subtracts the average to obtain the periodic fluctuation $\mathbf{F_{per}} =
\mathbf{F}-\mathbf{F_{box}}$ and its Fourier transform $\hat{\mathbf{H}} = \mathcal
F(\mathbf{F_{per}})$, and inverts the discrete gradient,

\begin{equation}
\hat u_{per,i} = -i\, e^{-i \vec k \cdot \vec h / 2}\, \frac{\hat H_{ij}\, q_j}{q^2},
\end{equation}

where $\vec q$ is the wave vector of the
[!param](/TensorComputes/Postprocess/ComputeDisplacements/gradient_operator) and the phase factor
shifts the result by half a cell $\vec h/2$ from the cell centers to the nodes. The periodic part
is wrapped around onto the last node layer, and the displacement is

\begin{equation}
\vec u = \vec u_{aff} + \vec u_{per}.
\end{equation}

The `gradient_operator` must match the one used by [FFTMechanics](FFTMechanics.md). With `ROTATED`
the rotated finite difference gradient of the nodal displacements reproduces $\mathbf{F}$ to
round-off; with `FOURIER` it does so to second order in the grid spacing. A mismatch with an
[FFTMechanics](FFTMechanics.md) object that updates the same deformation gradient is reported as
an error.

## Decomposed domains

On a domain that is decomposed over multiple MPI ranks (`FFT_SLAB` and `FFT_PENCIL`
[!param](/Domain/parallel_mode)) every rank holds a block with one more node than local cells in
every direction. The upper node layer along each axis duplicates the first node layer of the
neighboring rank (or of the rank itself along axes that are not decomposed), so neighboring blocks
share their boundary nodes and the rotated finite difference gradient can be evaluated in every
local cell without further communication.

Along an axis that is not decomposed the upper node layer is the periodic image of the first local
layer. Along a decomposed axis $d$ it belongs to the neighboring rank and is obtained without a
halo exchange from the shift theorem: a shift by one cell is the phase factor $e^{i k_d h_d}$ in
Fourier space, so the last local layer of $\mathcal F^{-1}(e^{i k_d h_d}\, \hat u_{per})$ is the
first layer of the neighbor. Node layers on edges and corners shared by several decomposed axes
use the field shifted along all of them. This takes one additional inverse transform per non-empty
subset of the decomposed axes, i.e. one for a slab decomposition and three for a pencil
decomposition. No additional transforms are performed in serial.

Nodal displacements are not available with the `REAL_SPACE` parallel mode, which provides no
Fourier transforms; the object stops with an error in that case.

!syntax parameters /TensorComputes/Postprocess/ComputeDisplacements

!syntax inputs /TensorComputes/Postprocess/ComputeDisplacements

!syntax children /TensorComputes/Postprocess/ComputeDisplacements


## Visualizing displaced domains in Paraview

1. When using [XDMF output](XDMFTensorOutput.md), ensure that the [!param](/TensorOutputs/XDMFTensorOutput/transpose) parameter is set to `true` (default). This counters the Paraview XDMF reader [issue described here](https://discourse.paraview.org/t/axis-swapped-with-xdmf-topologytype-3dcorectmesh/3059/4).

2. Add a `Calculator` filter with

   - `iHat * disp_x + jHat * disp_y + kHat * disp_z` for 3d
   - `jHat * disp_x + kHat * disp_y` for 2d (this is the part of the +cooked+ XDMF implememntation in Paraview that the `transpose` can not completely fix)

3. Add a `Warp By Vector` filter to apply the result vector from the calculator as displacements

