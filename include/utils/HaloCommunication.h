/**********************************************************************/
/*                     DO NOT MODIFY THIS HEADER                      */
/*            Marlin, a Fourier spectral solver for MOOSE             */
/*                                                                    */
/*            Copyright 2024 Battelle Energy Alliance, LLC            */
/**********************************************************************/

#pragma once

#include <torch/torch.h>

#include <functional>

class DomainAction;

namespace HaloCommunication
{

/// fills the ghost layers on a non-periodic physical domain face (axis d, lower or upper side)
using BoundaryFill = std::function<void(unsigned int d, bool lower)>;

/**
 * Fill the ghost_layers innermost ghost layers of a halo-padded tensor from the neighbouring
 * ranks and periodic images. The spatial axes of the tensor are the owned extent plus a uniform
 * halo on either side (trailing non-spatial axes are allowed). Neighbours are found from the
 * per-rank owned boxes, so any axis-aligned box decomposition works (REAL_SPACE grids, FFT slabs
 * and FFT pencils).
 *
 * Ghost layers on a non-periodic physical face are filled by fill_boundary, or left untouched if
 * it is empty. Axis skip_axis (if >= 0) is not exchanged at all. The exchange is collective over
 * the domain communicator.
 */
void exchangeGhostTensor(torch::Tensor & tensor,
                         unsigned int ghost_layers,
                         const DomainAction & domain,
                         const BoundaryFill & fill_boundary = {},
                         int skip_axis = -1);

} // namespace HaloCommunication
