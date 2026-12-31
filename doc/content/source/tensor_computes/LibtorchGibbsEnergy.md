# LibtorchGibbsEnergy

!syntax description /TensorComputes/Solve/LibtorchGibbsEnergy

## Overview

Evaluates a Gibbs energy $G(h_1, \dots, h_p, c_1, \dots, c_n)$ given as a TorchScript model, e.g. a
neural network fitted to thermodynamic data, and its derivatives by automatic differentiation. The
inputs are the [!param](/TensorComputes/Solve/LibtorchGibbsEnergy/phase_fractions) $h_\alpha$
followed by the [!param](/TensorComputes/Solve/LibtorchGibbsEnergy/concentrations) $c_i$, in the
order the model expects them. At every grid cell the compute stacks them into one row of the model
input, so the model maps a batch of shape $[n_\text{cells}, p + n]$ to one energy per row.

The compute writes $G$ to its `buffer`, the derivatives $\partial G / \partial h_\alpha$ (the
driving forces of the phase fractions) to the
[!param](/TensorComputes/Solve/LibtorchGibbsEnergy/domega_detas) buffers, and the chemical
potentials $\partial G / \partial c_i$ to the
[!param](/TensorComputes/Solve/LibtorchGibbsEnergy/chem_pots) buffers, one per phase fraction and
one per concentration.

The model in [!param](/TensorComputes/Solve/LibtorchGibbsEnergy/libtorch_model_file) is a
TorchScript file (`torch.jit.save`), found with the MOOSE data file search (e.g.
`marlin:libtorch_gibbs_energy/torch_NN_gibbs_model.pt`). It is moved to the compute device and
floating point precision of the simulation when it is loaded.

## Example Input File Syntax

A KKS phase-field model with the bulk energy from a neural network:

!listing test/tests/kks/KKS_libtorch.i block=TensorComputes/Solve/G_func

!syntax parameters /TensorComputes/Solve/LibtorchGibbsEnergy

!syntax inputs /TensorComputes/Solve/LibtorchGibbsEnergy

!syntax children /TensorComputes/Solve/LibtorchGibbsEnergy
