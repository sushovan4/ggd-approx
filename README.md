# Code for "Approximating the Geometric Graph Distance: A Metric Relaxation, an Approximation Scheme, and Hardness"

Python 3.11+, with `numpy`, `scipy` (HiGHS for the integer programs), `matplotlib`, `POT` (`ot`, for the graph mover's
distance), and `rdkit` (QM9 only). Every script prints its usage in its docstring; all arguments are paths or sizes.

## What reproduces what

| Paper | Script(s) |
|---|---|
| Exact GGD as a 0-1 integer program (used throughout) | `code/ggd_exact.py` |
| Brute-force GGD for tiny graphs, relaxed distances RGGD and RGGD_Delta, assignment upper bound | `code/ggd.py`, `code/ggd_bounds.py` |
| Algorithm 1 (the approximation scheme) and its test, Section 5.4 | `code/ptas/ptas.py`, `code/ptas/test_ptas.py` |
| Section 7, IAM Letter: exact GGD against the bounds, certified nearest-neighbour search | `code/letter_study.py`, `code/letter_report.py` |
| RGGD_Delta on Letter and QM9, and its comparison with RGGD | `code/letter_rggd_delta.py`, `code/qm9_rggd_delta.py`, `code/rggd_delta_report.py` |
| QM9 conformers: class parameters, exact GGD, correspondence and decoys | `code/qm9_study.py` |
| Figure 8 (distributions of GGD/RGGD and of the assignment bound over GGD) | `code/fig_bracket.py` |
| Comparison with other distances on the four datasets of Chambers et al. (Table 1) | `code/cccg_study.py`, `code/cccg_fixed_delta.py`, `code/cccg_ties.py`, `code/cccg_ties_check.py`, `code/cccg_report.py` |

`gmd.py`, `letter_common.py` and `toy_geometric_graphs.py` are helpers imported by the scripts above (baselines
and loaders).

## Data

- **IAM Letter** (Riesen and Bunke 2008), in the JSON form distributed with the public code of the graph mover's
  distance (arXiv:2306.02133). The Letter scripts take the root of that code as their first argument (`GGDLIB_DIR`):
  they read `GGDLIB_DIR/data/Letter/json/<LEVEL>/` and `GGDLIB_DIR/data/Letter/PROTOTYPE/`, and import its
  `src/graph.py` and `src/GMD.py` for the graph mover's distance baseline.
- **QM9**, the SDF file of the 133,885 molecules (`gdb9.sdf`); conformers are generated with RDKit inside the script.
- **The four datasets of Chambers et al.** (letters, Passiflora leaves, Chinese characters, synthetic), as released with
  their paper; `DATA_ROOT` is the folder that contains them.

## Typical runs

```
python3 code/ptas/test_ptas.py                        # Section 5.4
python3 code/letter_study.py GGDLIB_DIR LOW 0 1 out/letter     # one task of the Letter study (split with TASK/NTASKS)
python3 code/letter_report.py out/letter out/letter.json
python3 code/qm9_study.py gdb9.sdf 500 5 0 1 out/qm9
python3 code/cccg_study.py DATA_ROOT letters 0 1 out/cccg_letters_cv1 1.0
```

The test of Algorithm 1 is not part of the proofs; it runs the algorithm on small instances.
