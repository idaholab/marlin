# Mechanics solver benchmarks

Convergence benchmarks for `FFTMechanics` (finite strain, St. Venant-Kirchhoff phases, macroscopic
shear applied in one step).

## Files

- `fft_mech_bench.py` - PyTorch reference implementation. `solve_baseline` is a line-by-line port
  of the `FFTMechanics` solver as it was before the reference material solver was added
  (rank four projection tensor including Nyquist modes, CG warm started from the previous Newton
  update); `solve_pcg` mirrors `preconditioner = REFERENCE_MATERIAL`. It sweeps phase contrast,
  soft inclusions, material model, K/mu ratio, resolution, odd/even grids, load, and 3D cases and
  prints markdown tables. Run with any Python that has torch:
  `python fft_mech_bench.py --suite all` (about 8 min on a laptop CPU), or a single suite with
  `--suite contrast|soft|neohookean|poisson|resolution|grid|load|3d`.
- `results.md` - output of `--suite all`.
- `inclusion.i` - the circular inclusion case as a Marlin input. Solver variants are selected on
  the command line, e.g.

      marlin-opt -i inclusion.i --compute-device cpu contrast=1000 gradient_operator=FOURIER

  `verbose = true` prints the cumulative linear iteration count per Newton iteration. Use
  `--compute-device cpu` (double precision); in single precision (e.g. the `mps` default on Apple
  hardware) the residual floors near 1e-7 and the tight tolerances here are unreachable.

## Metric

Work is counted in tangent applications; each one is accompanied by exactly one forward/inverse
FFT pair in every solver variant, so the count is hardware independent. In the Python tables all
variants are iterated to the same equilibrium residual `|G:P|/|P| < 1e-8`, measured with each
variant's own discrete gradient. Columns:

| column | meaning |
|---|---|
| as is | previous scheme: CG on `G:K`, warm started from the previous Newton update |
| as is, x0=0 | same, but each linear solve starts from zero |
| PCG | reference material preconditioned Newton-PCG, Fourier gradient, Nyquist modes excluded |
| PCG+EW | PCG with Eisenstat-Walker forcing (prototype only, not adopted) |
| PCG rotated | PCG with Willot's rotated finite difference gradient |

## Marlin results (`inclusion.i`, n = 63 unless noted, CPU, double precision)

Newton iterations / linear iterations for the loaded step, relative tolerance 1e-8. "previous" is
`FFTMechanics` before the changes described above; `NONE` is the same projection scheme with the
Nyquist modes excluded and zero initial guesses. Both converge on the norm of the Newton update,
`REFERENCE_MATERIAL` on the residual energy norm.

St. Venant-Kirchhoff phases (`HyperElasticIsotropic`):

| case | previous | `NONE`, `FOURIER` | `REFERENCE_MATERIAL`, `FOURIER` | `REFERENCE_MATERIAL`, `ROTATED` (default) |
|---|---|---|---|---|
| contrast 100 | 6 / 343 | 6 / 207 | 5 / 109 | 5 / 96 |
| contrast 10000 | 7 / 2547 | 7 / 1549 | 5 / 654 | 6 / 169 |
| contrast 0.01 (soft) | 8 / 1394 | 9 / 1120 | 20 / 1548 | 5 / 122 |
| contrast 0.001 (soft) | not converged in 30 (5563) | 22 / 3123 | 24 / 3151 | 5 / 186 |
| contrast 100, n = 64 | 24 / 63103 (16.6 s) | 6 / 218 (0.5 s) | 5 / 109 (0.5 s) | 5 / 92 (0.5 s) |
| contrast 100, n = 255 | 6 / 355 (2.7 s) | 6 / 209 (1.9 s) | 5 / 112 (1.4 s) | 5 / 97 (1.3 s) |
| contrast 100, n = 256 | not converged in 30 (81021, 337 s) | 6 / 220 (1.5 s) | 5 / 109 (1.2 s) | 5 / 98 (1.2 s) |

Neo-Hookean phases (`model=NeoHookeanIsotropic`):

| case | `REFERENCE_MATERIAL`, `FOURIER` | `REFERENCE_MATERIAL`, `ROTATED` (default) |
|---|---|---|
| contrast 100 | 5 / 104 | 5 / 81 |
| contrast 10000 | 5 / 640 | 5 / 102 |
| contrast 0.01 (soft) | 12 / 536 | 5 / 105 |
| contrast 0.001 (soft) | not converged in 30 (897) | 5 / 146 |

## Observations

- Even grids broke the previous scheme: its projection was not idempotent at the Nyquist modes
  (`|GGa - Ga|/|Ga|` is about 4e-2 on a 32x32 grid), so CG stagnated once the residual reached
  roughly 1e-7 and then ran to `l_max_its` in every Newton iteration.
- Warm starting CG from the previous Newton update cost the previous scheme 45-65% more linear
  iterations than starting from zero.
- The reference material preconditioner reduces the linear iteration count by up to a further
  40% at contrasts of 10-100 and by little at contrasts of 1000 and above. It does not help near
  incompressibility (K/mu = 2000 in `results.md`), where it needs more iterations than the
  unpreconditioned scheme.
- The rotated gradient matters most. With the Fourier gradient, ringing at sharp interfaces drives
  cells of soft phases through the St. Venant-Kirchhoff instability and Newton needs 10-30
  iterations; with the rotated gradient it needs 5-7 at every contrast tested.
- The Neo-Hookean model does not remove the need for the rotated gradient: with the Fourier
  gradient and a soft inclusion of contrast 0.001 Newton still fails to converge in 30 iterations.
- The rotated scheme is a different discretization: effective stresses differ from the Fourier
  ones by 2e-3 relative at n = 63 and by 5e-4 at n = 255 (contrast 100 inclusion).
