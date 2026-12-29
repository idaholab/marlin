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
| contrast 100 | 6 / 338 | 6 / 204 | 5 / 106 | 5 / 95 |
| contrast 10000 | 7 / 2456 | 7 / 1605 | 5 / 576 | 6 / 177 |
| contrast 0.01 (soft) | 13 / 1367 | not converged in 30 (1773) | 11 / 620 | 5 / 124 |
| contrast 0.001 (soft) | not converged in 30 (6163) | not converged in 30 (4276) | 30 / 4793 | 5 / 191 |
| contrast 100, n = 64 | 27 / 70077 (32.5 s) | 6 / 222 (0.9 s) | 5 / 108 (1.1 s) | 5 / 93 (1.1 s) |
| contrast 100, n = 255 | 6 / 350 | 6 / 208 | 5 / 110 | 5 / 96 |
| contrast 100, n = 256 | not converged in 30 (82491, 539 s) | 6 / 222 (2.8 s) | 5 / 111 (2.4 s) | 5 / 97 (2.2 s) |

Neo-Hookean phases (`model=NeoHookeanIsotropic`):

| case | `REFERENCE_MATERIAL`, `FOURIER` | `REFERENCE_MATERIAL`, `ROTATED` (default) |
|---|---|---|
| contrast 100 | 5 / 102 | 5 / 87 |
| contrast 10000 | 9 / 1054 | 5 / 110 |
| contrast 0.01 (soft) | 11 / 514 | 5 / 104 |
| contrast 0.001 (soft) | stops after 12 / 525: inverted cell rejected | 5 / 157 |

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
  gradient and a soft inclusion of contrast 0.001 the Newton steps keep producing inverted cells
  (J <= 0), which the model rejects, and the solve stops with an error.
- The soft inclusion cases with the Fourier gradient are erratic: iteration counts change a lot
  with small changes of the discretized geometry, and the projection scheme without the Nyquist
  modes fails at contrast 0.01 where the previous one converged.
- The rotated scheme is a different discretization: effective stresses differ from the Fourier
  ones by 2e-3 relative at n = 63 and by 5e-4 at n = 255 (contrast 100 inclusion).
