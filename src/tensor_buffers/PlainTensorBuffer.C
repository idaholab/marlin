/**********************************************************************/
/*                     DO NOT MODIFY THIS HEADER                      */
/*            Marlin, a Fourier spectral solver for MOOSE             */
/*                                                                    */
/*            Copyright 2024 Battelle Energy Alliance, LLC            */
/*                        ALL RIGHTS RESERVED                         */
/**********************************************************************/

#include "MooseError.h"
#include "PlainTensorBuffer.h"
#include "MarlinUtils.h"
#include "DomainAction.h"
#include "TensorProblem.h"
#include "Lattice.h"

#ifdef LIBMESH_HAVE_HDF5
#include "hdf5.h"
#endif

registerMooseObject("MarlinApp", PlainTensorBuffer);
// Former NEML2 v2 typed buffers. NEML2 v3 exchanges plain torch tensors. The date is when the
// old names stop being accepted.
registerMooseObjectRenamed("MarlinApp", VectorTensor, "06/01/2027 00:00", PlainTensorBuffer);
registerMooseObjectRenamed("MarlinApp", SR2Tensor, "06/01/2027 00:00", PlainTensorBuffer);

InputParameters
PlainTensorBuffer::validParams()
{
  InputParameters params = TensorBuffer<torch::Tensor>::validParams();
  params.addClassDescription("Tensor buffer over the local grid, with optional value dimensions.");
  params.addParam<std::vector<std::string>>(
      "value_dimensions",
      {},
      "Trailing value dimensions after the spatial ones. Each entry is a size, 'Q' (the number "
      "of velocities of the `[Lattice]`) or 'dim' (the domain dimension).");
  params.addParam<MooseEnum>("dtype", MooseEnum("float int", "float"), "Data type of the entries.");
  params.addParam<FileName>(
      "file",
      "HDF5 file to read a scalar field from. Its dataset is named after the file (without "
      "'.h5') and spans the global grid; each rank reads its owned cells.");
  return params;
}

PlainTensorBuffer::PlainTensorBuffer(const InputParameters & parameters)
  : TensorBuffer<torch::Tensor>(parameters), _is_integer(getParam<MooseEnum>("dtype") == "int")
{
  if (isParamValid("file") && !getParam<std::vector<std::string>>("value_dimensions").empty())
    paramError("file", "Only a scalar field (no value_dimensions) can be read from a file.");
}

std::vector<int64_t>
PlainTensorBuffer::valueDimensions() const
{
  std::vector<int64_t> dims;
  for (const auto & entry : getParam<std::vector<std::string>>("value_dimensions"))
    if (entry == "Q")
    {
      if (!_tensor_problem->hasLattice())
        paramError("value_dimensions", "'Q' requires a [Lattice].");
      dims.push_back(_tensor_problem->getLattice()._q);
    }
    else if (entry == "dim")
      dims.push_back(_domain.getDim());
    else
    {
      std::size_t pos = 0;
      int64_t size = -1;
      try
      {
        size = std::stoll(entry, &pos);
      }
      catch (const std::exception &)
      {
      }
      if (pos != entry.size() || size < 1)
        paramError("value_dimensions", "Entry '", entry, "' is not a positive size, 'Q' or 'dim'.");
      dims.push_back(size);
    }
  return dims;
}

void
PlainTensorBuffer::init()
{
  if (!_tensor_problem)
    mooseError("TensorProblem pointer not initialized for PlainTensorBuffer.");

  _u = torch::zeros(_tensor_problem->getLocalTensorShape(valueDimensions()),
                    _is_integer ? MooseTensor::intTensorOptions()
                                : MooseTensor::floatTensorOptions());

  if (isParamValid("file"))
    readTensorFromHdf5();
}

void
PlainTensorBuffer::makeCPUCopy()
{
  if (!_u.defined())
    return;

  if (_cpu_copy_requested)
  {
    if (_u.is_cpu())
      _u_cpu = ownedView().clone().contiguous();
    else
      _u_cpu = ownedView().cpu().contiguous();
  }
}

void
PlainTensorBuffer::readTensorFromHdf5()
{
#ifdef LIBMESH_HAVE_HDF5
  const FileName tensor_file_name = getParam<FileName>("file");
  auto tensor_file_char = tensor_file_name.c_str();

  hid_t plist_id = H5Pcreate(H5P_FILE_ACCESS);
  H5Pset_fapl_mpio(plist_id, _domain.comm().get(), MPI_INFO_NULL);
  hid_t file_id = H5Fopen(tensor_file_char, H5F_ACC_RDONLY, plist_id);
  H5Pclose(plist_id);

  if (file_id < 0)
    mooseError("Failed to open h5 file");

  std::string dataset_name = tensor_file_name.substr(0, tensor_file_name.size() - 3);
  auto last_slash = dataset_name.find_last_of("/\\");
  if (last_slash != std::string::npos)
    dataset_name = dataset_name.substr(last_slash + 1);

  hid_t dataset_id = H5Dopen2(file_id, dataset_name.c_str(), H5P_DEFAULT);
  if (dataset_id < 0)
    mooseError("Failed to obtain dataset from h5 file");

  hid_t dataspace_id = H5Dget_space(dataset_id);
  const hsize_t h5_rank = H5Sget_simple_extent_ndims(dataspace_id);
  std::vector<hsize_t> dims(h5_rank);
  H5Sget_simple_extent_dims(dataspace_id, dims.data(), NULL);
  hid_t datatype_id = H5Dget_type(dataset_id);

  auto read_and_process_tensor =
      [&](auto type_dummy, c10::ScalarType torch_dtype, const torch::TensorOptions & moose_options)
  {
    using T = decltype(type_dummy);
    auto r = _domain.comm().rank();
    std::array<int64_t, 3> begin{0, 0, 0}, end{1, 1, 1};

    if (_domain.comm().size() > 1)
      _domain.getLocalBounds(r, begin, end);
    else
      for (int i = 0; i < static_cast<int>(h5_rank); i++)
      {
        begin[i] = 0;
        end[i] = dims[i];
      }

    std::vector<hsize_t> start(h5_rank), count(h5_rank);
    int64_t local_elements = 1;
    for (int i = 0; i < static_cast<int>(h5_rank); i++)
    {
      start[i] = begin[i];
      count[i] = end[i] - begin[i];
      local_elements *= count[i];
    }

    H5Sselect_hyperslab(dataspace_id, H5S_SELECT_SET, start.data(), NULL, count.data(), NULL);
    hid_t memspace_id = H5Screate_simple(h5_rank, count.data(), NULL);

    hid_t xfer_plist = H5Pcreate(H5P_DATASET_XFER);
    H5Pset_dxpl_mpio(xfer_plist, H5FD_MPIO_COLLECTIVE);

    std::vector<T> buffer(local_elements);
    H5Dread(dataset_id, datatype_id, memspace_id, dataspace_id, xfer_plist, buffer.data());

    std::vector<int64_t> local_torch_dims(count.begin(), count.end());
    auto local_cpu_tensor = torch::from_blob(buffer.data(), local_torch_dims, torch_dtype).clone();

    _u = torch::ones(_tensor_problem->getLocalTensorShape({}), moose_options);
    const auto halo = _tensor_problem->getMaxGhostLayer();
    torch::Tensor u_owned = _u;
    for (unsigned int d = 0; d < _domain.getDim(); d++)
      u_owned = u_owned.narrow(d, halo, local_cpu_tensor.size(d));

    u_owned.copy_(local_cpu_tensor.to(moose_options));

    H5Pclose(xfer_plist);
    H5Sclose(memspace_id);
  };

  if (_is_integer)
    read_and_process_tensor(int64_t{}, torch::kInt64, MooseTensor::intTensorOptions());
  else
    read_and_process_tensor(double{}, torch::kFloat64, MooseTensor::floatTensorOptions());

  H5Tclose(datatype_id);
  H5Sclose(dataspace_id);
  H5Dclose(dataset_id);
  H5Fclose(file_id);
#else
  mooseError("MOOSE was built without HDF5 support.");
#endif
}
