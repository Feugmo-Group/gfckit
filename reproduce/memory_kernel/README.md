# Reproducing the memory-kernel data-requirements study

This folder reproduces the figures, tables and numbers of the study of how much
observation a fitted memory kernel needs, including its supplementary tables.

## Setup

```bash
git clone https://github.com/Feugmo-Group/gfckit && cd gfckit
python -m venv .venv && source .venv/bin/activate
pip install -e .
```

Results were produced with Python 3.12.9. `uv.lock` pins the dependency
versions. The two measured datasets (Oxford Battery Degradation Dataset 1 and
Zhang et al. 2020, Zenodo 3633835) are fetched by
`reproduce/battery/fetch_real_data.sh`; the synthetic steps need no data.

## Run

```bash
reproduce/memory_kernel/run_all.sh          # all steps except the noise study
reproduce/memory_kernel/run_all.sh --full   # adds the tempered noise study (about 1.5 h on 20 cores)
```

One log per step is written to `reproduce/memory_kernel/logs/`. Set
`GFCKIT_FIGURE_DIR` to copy the figures to a second directory.

## What each script produces

| Script | Output |
|---|---|
| `generate_benchmark.py` | benchmark diagnostic figure |
| `order_identification.py`, `mk_order_noise.py` | effective-order recovery against noise (200 realizations per level) |
| `mk_multicondition.py` | tempered benchmark: history check, clean recovery, loss surfaces, profiles, forward check, noise study (stages `check recover surface profile forward noise`) |
| `mk_fig5.py` | tempered-recovery figure, from the saved surfaces, profiles and noise study |
| `delevie_validation.py` | de Levie validation figure |
| `spectrum_forward_check.py`, `spectrum_convergence.py` | forward consistency, Adam and L-BFGS-B runs of the two-order benchmark |
| `mk_spectrum_controls.py` | simplex and direct two-order controls |
| `mk_oxide_control.py`, `identify_nonpowerlaw.py` | single-order oxide control and the spectrum figure |
| `keystone_construction.py`, `mk_range_checks.py` | ambiguity example and slope-coverage windows |
| `dynamic_range_study.py` | dynamic-range figure |
| `real_window.py`, `mk_cell_table.py` | real-cell windows, per-cell table, block bootstrap |
| `mechanistic_reference_check.py`, `sei_solver_convergence.py`, `physical_data.py` | solver checks and mechanistic figure |
| `mk_l1_convergence.py` | grid-refinement table of the L1 scheme |

Intermediate results from the `mk_*` scripts are written to
`data/synthetic/memory_kernel/`.

## Seeds

All random draws are seeded. Noise realization `r` in the tempered noise study
uses seed `1000 + r`, and the single-order noise benchmark uses
`PRNGKey(10000 + r)`. The bootstrap resampling in the per-cell table uses `default_rng(0)` (block
length 10). In the spectrum controls, `default_rng(0)` draws the nine random
starts of the direct two-order fit, `default_rng(1)` the three Dirichlet starts
of the simplex fits, and `default_rng(500 + r)` the noise of realization `r` in
the noisy direct fit. The Adam and L-BFGS-B random starts of the two-order
benchmark use `PRNGKey(s)` for `s = 1, 2, 3`.

## Tests

```bash
pip install pytest && pytest tests
```

`tests/test_operators.py` includes the grid-refinement test of the L1 scheme.
