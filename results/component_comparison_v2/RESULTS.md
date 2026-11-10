# Corrected topology-only component comparison

Input ordering version 2; six structural features; all component siblings grouped by parent before splitting. No geometry, zoning, or output-derived features. Three seeds: 42, 43, 44. Same 4115 training, 457 validation, and 800 test parents. Best validation accuracy checkpoint per seed.

| Training treatment | Mean test accuracy | Seed standard deviation | Mean macro F1 |
|---|---:|---:|---:|
| whole_graphs | 56.06% | 0.20 pp | 43.10% |
| components | 57.19% | 0.25 pp | 44.49% |

Independent components improve exact accuracy by 1.13 percentage points in this matched corrected-order comparison.

These are means of individual model scores. The later topology accuracy search also tests probability ensembles; its ensemble baseline scores differ.
