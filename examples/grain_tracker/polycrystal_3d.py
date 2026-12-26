#!/usr/bin/env python3
"""Generate a large 3D isotropic polycrystal grain growth input that uses far
fewer order parameters than grains.

The PolycrystalVoronoi initial condition builds a diffuse periodic Voronoi
tessellation of random seeds on the compute device and distributes the grains
over the order parameters such that touching grains never share one. The
GrainTracker then keeps grains on the same order parameter at least
2*halo_width cells apart by moving grains to other order parameters (this
already happens once for the initial condition), tracks the grain identities
starting from the seed indices, and a GrainProperty attaches a random
orientation to every grain.

    ./polycrystal_3d.py > polycrystal_3d.i                    # 1200 grains, 256^3, 24 OPs
    ./polycrystal_3d.py --grains 9600 --nx 512 > polycrystal_3d_512.i
    ./polycrystal_3d.py --grains 60 --nx 64 --ops 16 --steps 5 --substeps 100 > small.i

    marlin-opt -i polycrystal_3d.i                            # one device
    mpiexec -n 2 marlin-opt -i polycrystal_3d_512.i Domain/parallel_mode=FFT_SLAB Domain/gpu_aware_mpi=true

Keep nx^3/grains near 14000 cells per grain (the default) when scaling; smaller
grains need more order parameters for the same halo_width.

Every rank uses the first CUDA device it sees. Either show each rank one GPU
(e.g. set CUDA_VISIBLE_DEVICES per rank from the devices the scheduler
assigned) or pass --gpus N, which lists cuda:0..N-1 in Domain/device_names.

Measured on NVIDIA H200 GPUs (141 GB), single precision, 24 order parameters,
50 time steps of 200 substeps, CUDA-aware OpenMPI. Memory is what nvidia-smi
reports, which includes memory the allocator caches:

  case    GPUs  memory per GPU  time per substep  wall time
  256^3   1          24 GB          0.040 s          7 min
  256^3   2          18 GB          0.064 s         11 min
  512^3   2         134 GB          0.45 s          76 min

Use one GPU while the case fits: 256^3 is slower on two. Per rank, plan for
about 2 GB per million cells with 24 order parameters; it scales with their
number. The inputs set single precision; double (the default on CUDA) needs
twice the memory.

With more than one rank set Domain/gpu_aware_mpi=true if the MPI library is
CUDA-aware. Without it every transform copies the fields through the host,
which made the 512^3 case 45 times slower (20 s per substep, GPUs mostly
idle, on 2 as well as on 4 GPUs).
"""
import argparse
import math

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
parser.add_argument("--grains", type=int, default=1200, help="number of grains")
parser.add_argument("--ops", type=int, default=24, help="number of order parameters")
parser.add_argument("--nx", type=int, default=256, help="grid cells per direction")
parser.add_argument("--steps", type=int, default=50, help="number of time steps")
parser.add_argument("--substeps", type=int, default=200, help="solver substeps per time step")
parser.add_argument("--dt", type=float, default=2.5, help="time step (the tracker runs once per time step)")
parser.add_argument("--halo-width", type=int, default=3, help="GrainTracker halo_width (cells)")
parser.add_argument("--seed", type=int, default=1, help="random seed of the grain positions")
parser.add_argument("--gpus", type=int, default=0,
                    help="number of CUDA devices per node; MPI ranks on a node are assigned to them in turn")
parser.add_argument("--precision", choices=["SINGLE", "DOUBLE"], default="SINGLE", help="floating point precision")
parser.add_argument("--xdmf", action="store_true", help="write the dominant grain id, the dominant order parameter index and the\n"
                    "order parameter overlap (grain boundaries) as XDMF/HDF5")
parser.add_argument("--xdmf-interval", type=int, default=1, help="write XDMF output every N time steps")
parser.add_argument("--no-table", action="store_true", help="omit the per-grain table (GrainTrackerData)")
parser.add_argument("--solver", choices=["spectral", "explicit_fd", "implicit_fd"], default="spectral",
                    help="spectral: semi-implicit Fourier spectral (default)\n"
                    "explicit_fd: forward Euler with the finite difference Laplacian\n"
                    "implicit_fd: backward Euler diffusion with the finite difference Laplacian\n"
                    "(ImplicitFDSolver, bulk term lagged). The finite difference solvers run with\n"
                    "Domain/parallel_mode=REAL_SPACE on more than one rank. With implicit_fd every\n"
                    "time step is one solve (no substeps): --dt is the solver step and the tracker\n"
                    "and the output run every --substeps steps, so --steps counts tracker intervals\n"
                    "as for the other solvers")
parser.add_argument("--linear-solver", choices=["AUTO", "PETSC", "TORCH_PCG"], default="TORCH_PCG",
                    help="linear solver of implicit_fd (PETSC needs double precision)")
parser.add_argument("--l-tol", type=float, default=1e-5, help="linear tolerance of implicit_fd")
parser.add_argument("--time-order", type=int, choices=[1, 2], default=1,
                    help="order of the time integration: spectral predictor and corrector order,\n"
                    "implicit_fd backward Euler (1) or BDF2 (2)")
parser.add_argument("--nonlinear", action="store_true",
                    help="implicit_fd: iterate the bulk term to the fully implicit step (Picard)")
parser.add_argument("--nl-rel-tol", type=float, default=1e-4, help="relative tolerance of --nonlinear")
args = parser.parse_args()

n_grains, n_op, nx, hw = args.grains, args.ops, args.nx, args.halo_width
dx = 0.4
side = nx * dx
interface_width = 1.6  # four cells
# keep seeds apart by 60% of the mean grain spacing: no tiny initial grains
min_seed_distance = 0.6 * side / n_grains ** (1 / 3)

# model parameters (isotropic grain boundary energy)
gb_energy = 0.65
g0, f0 = math.sqrt(2) / 3, 1 / 8
kappa = gb_energy * interface_width * math.sqrt(f0) / g0
mu = gb_energy / (g0 * interface_width * math.sqrt(f0))

ops = [f"gr{i}" for i in range(n_op)]
op_list = " ".join(ops)
command = " ".join(
    f"--{k.replace('_', '-')}" + ("" if v is True else f" {v}") for k, v in vars(args).items()
    if v is not False and not (k == "xdmf_interval" and not args.xdmf)
    and not (k == "solver" and v == "spectral")
    and not (k in ("linear_solver", "l_tol") and args.solver != "implicit_fd")
    and not (k == "time_order" and v == 1) and not (k == "nl_rel_tol" and not args.nonlinear)
)
devices = ""
if args.gpus > 0:
    devices = f"  device_names = '{' '.join('cuda:%d' % i for i in range(args.gpus))}'\n"

out = []
emit = out.append
emit(f"# Isotropic 3D grain growth of {n_grains} grains on {n_op} order parameters.")
emit(f"# Generated by polycrystal_3d.py {command}\n")
emit(f"[Domain]\n  dim = 3\n  nx = {nx}\n  ny = {nx}\n  nz = {nx}\n  xmax = {side}\n  ymax = {side}\n"
     f"  zmax = {side}\n  periodic_directions = 'X Y Z'\n  mesh_mode = DUMMY\n"
     f"  floating_precision = {args.precision}\n{devices}"
     + ("  parallel_mode = REAL_SPACE\n" if args.solver != "spectral" else "") + "[]\n")

emit("[TensorComputes]\n  [Initialize]")
emit(f"    [grains]\n      type = PolycrystalVoronoi\n      op_buffers = '{op_list}'\n"
     f"      grain_id_buffer = initial_grain_id\n      num_grains = {n_grains}\n      seed = {args.seed}\n"
     f"      min_seed_distance = {min_seed_distance:.6g}\n      interface_width = {interface_width}\n    []")
if args.solver == "spectral":
    emit(f"    [L_kappa_laplacian]\n      type = ReciprocalLaplacianFactor\n      buffer = L_kappa_laplacian\n"
         f"      factor = {kappa}\n    []")
    emit("    [smooth]\n      type = DeAliasingTensor\n      method = HOULI\n      buffer = smooth\n    []")
emit("  []\n")

emit("  [Solve]")
emit(f"    [sumsq]\n      type = ParsedCompute\n      buffer = sumsq\n      inputs = '{op_list}'\n"
     f"      expression = '{'+'.join(g + '^2' for g in ops)}'\n    []")
bulk = lambda g: f"-{mu}*({g}^3-{g}+3*{g}*(sumsq-{g}^2))"
for g in ops:
    if args.solver == "spectral":
        emit(f"    [{g}_bar]\n      type = ForwardFFT\n      buffer = {g}_bar\n      input = {g}\n    []")
        emit(f"    [{g}_bulk]\n      type = ParsedCompute\n      buffer = {g}_bulk\n"
             f"      expression = '{bulk(g)}'\n      inputs = '{g} sumsq'\n    []")
        emit(f"    [NL_{g}]\n      type = ForwardFFT\n      buffer = NL_{g}\n      input = {g}_bulk\n    []")
        emit(f"    [NL_{g}_smooth]\n      type = ParsedCompute\n      buffer = NL_{g}_smooth\n"
             f"      expression = 'smooth*NL_{g}'\n      inputs = 'smooth NL_{g}'\n    []")
    elif args.solver == "explicit_fd":
        emit(f"    [{g}_lap]\n      type = FiniteDifferenceLaplacian\n      buffer = {g}_lap\n      input = {g}\n"
             f"      factor = {kappa}\n    []")
        emit(f"    [{g}_rate]\n      type = ParsedCompute\n      buffer = {g}_rate\n"
             f"      expression = '{g}_lap{bulk(g)}'\n      inputs = '{g} {g}_lap sumsq'\n    []")
    else:
        emit(f"    [{g}_dt]\n      type = TimeDerivativeOperator\n      buffer = {g}_dt\n      input = {g}\n"
             + ("      order = 2\n" if args.time_order == 2 else "") + "    []")
        emit(f"    [{g}_lap]\n      type = FiniteDifferenceLaplacian\n      buffer = {g}_lap\n      input = {g}\n"
             f"      factor = {-kappa}\n    []")
        emit(f"    [{g}_bulk]\n      type = ParsedCompute\n      buffer = {g}_bulk\n"
             f"      expression = '{bulk(g)}'\n      inputs = '{g} sumsq'\n    []")
emit("  []\n")

emit("  [Postprocess]")
emit(f"    [tracker]\n      type = GrainTracker\n      op_buffers = '{op_list}'\n      threshold = 0.1\n"
     f"      halo_width = {hw}\n      grain_id_buffer = grain_id\n"
     + (f"      interval = {args.substeps}\n" if args.solver == "implicit_fd" else "")
     + ("      grain_id_buffer_type = int32\n" if args.xdmf else "") +
     "      initial_grain_id_buffer = initial_grain_id\n      on_conflict = warn\n    []")
emit("    # a random orientation per grain as a quaternion field of the dominant grain\n"
     "    [orientation]\n      type = GrainProperty\n      grain_tracker = tracker\n"
     "      source = random_quaternion\n      seed = 1\n      grain_buffer = orientation\n    []")
emit(f"    [bnds]\n      type = ParsedCompute\n      buffer = bnds\n      inputs = '{op_list}'\n"
     f"      expression = '{'+'.join(g + '^2' for g in ops)}'\n    []")
if args.xdmf:
    emit("    # fields for visualization only: with the integer grain id of the tracker these replace\n"
         "    # the output of one field per order parameter\n"
         f"    [dominant_op]\n      type = DominantOrderParameter\n      buffer = dominant_op\n"
         f"      op_buffers = '{op_list}'\n      grain_tracker = tracker\n    []\n"
         f"    [gb_overlap]\n      type = GrainBoundaryOverlap\n      buffer = gb_overlap\n"
         f"      op_buffers = '{op_list}'\n      grain_tracker = tracker\n    []")
emit("  []\n[]\n")

emit("[Postprocessors]")
for value_type in ["count", "remapped", "conflicts", "nucleated", "split", "absorbed", "vanished"]:
    emit(f"  [{value_type}]\n    type = GrainTrackerPostprocessor\n    grain_tracker = tracker\n"
         f"    value_type = {value_type}\n  []")
emit("  [min_bnds]\n    type = TensorExtremeValuePostprocessor\n    buffer = bnds\n    value_type = MIN\n  []")
emit("  [int_bnds]\n    type = TensorIntegralPostprocessor\n    buffer = bnds\n  []")
emit("[]\n")

if not args.no_table:
    emit("[VectorPostprocessors]\n  [grain_data]\n    type = GrainTrackerData\n    grain_tracker = tracker\n"
         "    properties = orientation\n  []\n[]\n")

if args.solver == "spectral":
    emit(f"[TensorSolver]\n  type = AdamsBashforthMoulton\n  buffer = '{op_list}'\n"
         f"  reciprocal_buffer = '{' '.join(g + '_bar' for g in ops)}'\n"
         f"  linear_reciprocal = '{' '.join(['L_kappa_laplacian'] * n_op)}'\n"
         f"  nonlinear_reciprocal = '{' '.join('NL_' + g + '_smooth' for g in ops)}'\n"
         f"  substeps = {args.substeps}\n  predictor_order = {args.time_order}\n  corrector_order = {args.time_order}\n"
         "  corrector_steps = 1\n[]\n")
elif args.solver == "explicit_fd":
    emit(f"[TensorSolver]\n  type = RealSpaceForwardEuler\n  buffer = '{op_list}'\n"
         f"  time_derivative = '{' '.join(g + '_rate' for g in ops)}'\n  substeps = {args.substeps}\n[]\n")
else:
    emit(f"[TensorSolver]\n  type = ImplicitFDSolver\n  buffer = '{op_list}'\n"
         f"  operators = '{'; '.join(g + '_dt ' + g + '_lap' for g in ops)}'\n"
         f"  source = '{' '.join(g + '_bulk' for g in ops)}'\n"
         f"  linear_solver = {args.linear_solver}\n  l_tol = {args.l_tol}\n"
         + (f"  nonlinear_solve = true\n  nl_rel_tol = {args.nl_rel_tol}\n" if args.nonlinear else "") + "[]\n")

every = args.substeps if args.solver == "implicit_fd" else 1
if args.xdmf:
    emit("[TensorOutputs]\n  [xdmf]\n    type = XDMFTensorOutput\n    buffer = 'grain_id dominant_op gb_overlap'\n"
         "    output_mode = 'CELL CELL CELL'\n    enable_hdf5 = true\n"
         f"    execute_on = 'INITIAL TIMESTEP_END FINAL'\n    time_step_interval = {args.xdmf_interval * every}\n  []\n[]\n")

emit(f"[Executioner]\n  type = Transient\n  dt = {args.dt}\n  num_steps = {args.steps * every}\n[]\n\n"
     "[Outputs]\n"
     + (f"  [out]\n    type = CSV\n    time_step_interval = {every}\n  []\n" if every > 1 else "  csv = true\n")
     + "  perf_graph = true\n[]")
print("\n".join(out))
