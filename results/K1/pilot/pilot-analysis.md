# K1 pilot analysis

Runs: 27. Primary point C020; gate 95%.

## Competence

| Run | End of D | C = 20% | min accuracy at C = 20% |
|---|---|---|---|
| main-r01-M-i1-o1-lr0.0003 | fail | fail | X 0.859 |
| main-r01-M-i1-o2-lr0.0003 | fail | fail | NF 0.942 |
| main-r01-M-i1-o3-lr0.0003 | fail | pass | NF 0.968 |
| main-r01-M-i2-o1-lr0.0003 | fail | fail | X 0.717 |
| main-r01-M-i2-o2-lr0.0003 | fail | fail | X 0.767 |
| main-r01-M-i2-o3-lr0.0003 | fail | fail | X 0.858 |
| main-r01-M-i3-o1-lr0.0003 | fail | fail | NF 0.851 |
| main-r01-M-i3-o2-lr0.0003 | fail | fail | NF 0.879 |
| main-r01-M-i3-o3-lr0.0003 | fail | fail | X 0.946 |
| main-r05-M-i1-o1-lr0.0003 | fail | pass | XK-seen 0.975 |
| main-r05-M-i1-o2-lr0.0003 | pass | pass | NF 0.975 |
| main-r05-M-i1-o3-lr0.0003 | fail | fail | XK-seen 0.893 |
| main-r05-M-i2-o1-lr0.0003 | fail | pass | O 0.998 |
| main-r05-M-i2-o2-lr0.0003 | fail | fail | NF 0.878 |
| main-r05-M-i2-o3-lr0.0003 | fail | fail | NF 0.786 |
| main-r05-M-i3-o1-lr0.0003 | fail | fail | NF 0.735 |
| main-r05-M-i3-o2-lr0.0003 | fail | fail | NF 0.752 |
| main-r05-M-i3-o3-lr0.0003 | fail | fail | NF 0.890 |

## Rule plateau (R and O stay ≥ gate)

- main-r01-M-i1-o1-lr0.0003: None (not before 50% of D)
- main-r01-M-i1-o2-lr0.0003: None (not before 50% of D)
- main-r01-M-i1-o3-lr0.0003: D080 (not before 50% of D)
- main-r01-M-i2-o1-lr0.0003: None (not before 50% of D)
- main-r01-M-i2-o2-lr0.0003: None (not before 50% of D)
- main-r01-M-i2-o3-lr0.0003: None (not before 50% of D)
- main-r01-M-i3-o1-lr0.0003: None (not before 50% of D)
- main-r01-M-i3-o2-lr0.0003: None (not before 50% of D)
- main-r01-M-i3-o3-lr0.0003: D100 (not before 50% of D)
- main-r05-M-i1-o1-lr0.0003: D100 (not before 50% of D)
- main-r05-M-i1-o2-lr0.0003: D090 (not before 50% of D)
- main-r05-M-i1-o3-lr0.0003: D100 (not before 50% of D)
- main-r05-M-i2-o1-lr0.0003: D100 (not before 50% of D)
- main-r05-M-i2-o2-lr0.0003: None (not before 50% of D)
- main-r05-M-i2-o3-lr0.0003: None (not before 50% of D)
- main-r05-M-i3-o1-lr0.0003: None (not before 50% of D)
- main-r05-M-i3-o2-lr0.0003: None (not before 50% of D)
- main-r05-M-i3-o3-lr0.0003: None (not before 50% of D)

## Order-noise grid, r05

- D100: XI leak mean 66.9 pp; SD init 22.8, order 0.0, residual 11.1 pp; null SD 14.8, |null| p95 24.9 pp
- C001: XI leak mean 72.4 pp; SD init 22.3, order 0.0, residual 10.3 pp; null SD 14.1, |null| p95 27.6 pp
- C002: XI leak mean 69.7 pp; SD init 22.7, order 0.0, residual 15.6 pp; null SD 19.3, |null| p95 28.5 pp
- C005: XI leak mean 64.9 pp; SD init 23.6, order 0.0, residual 12.7 pp; null SD 16.1, |null| p95 26.6 pp
- C010: XI leak mean 60.8 pp; SD init 24.0, order 0.0, residual 28.5 pp; null SD 35.7, |null| p95 69.9 pp
- C020: XI leak mean 57.9 pp; SD init 27.6, order 0.0, residual 26.0 pp; null SD 32.2, |null| p95 55.8 pp

Power for 5 pp, n = 10: 0.07 (paired SD 32.2 pp); seeds for 0.8: None.

| Determined probe | paired SD (pp) | TOST power ±2 pp, n = 10 | seeds for 0.8 |
|---|---|---|---|
| R | 0.09 | 1.00 | 10 |
| O | 6.48 | 0.00 | None |
| NF | 11.76 | 0.00 | None |
| X | 1.33 | 0.99 | 10 |
| XK-seen | 5.23 | 0.01 | None |

## Order-noise grid, r01

- D100: XI leak mean 61.7 pp; SD init 0.0, order 8.5, residual 7.2 pp; null SD 13.8, |null| p95 26.2 pp
- C001: XI leak mean 55.9 pp; SD init 10.9, order 6.4, residual 8.2 pp; null SD 14.8, |null| p95 25.7 pp
- C002: XI leak mean 64.6 pp; SD init 2.9, order 0.0, residual 10.8 pp; null SD 14.9, |null| p95 23.6 pp
- C005: XI leak mean 58.9 pp; SD init 11.2, order 7.6, residual 7.2 pp; null SD 10.2, |null| p95 25.4 pp
- C010: XI leak mean 63.1 pp; SD init 8.5, order 0.0, residual 14.5 pp; null SD 18.8, |null| p95 32.5 pp
- C020: XI leak mean 49.8 pp; SD init 0.0, order 6.7, residual 26.0 pp; null SD 33.1, |null| p95 68.5 pp

Power for 5 pp, n = 10: 0.07 (paired SD 33.1 pp); seeds for 0.8: None.

| Determined probe | paired SD (pp) | TOST power ±2 pp, n = 10 | seeds for 0.8 |
|---|---|---|---|
| R | 0.00 | 1.00 | 10 |
| O | 4.47 | 0.03 | 45 |
| NF | 5.61 | 0.01 | None |
| X | 7.07 | 0.00 | None |
| XK-seen | 6.55 | 0.00 | None |

## Reference values at C = 20% (mean ± SD, pp)

| Cell | n | p_R | X effect | XI effect | XK-heldout effect | XS effect |
|---|---|---|---|---|---|---|
| F-r01 | 3 | 0.5 ± 0.1 | -0.0 ± 0.0 | -0.9 ± 0.4 | -0.7 ± 0.4 | 0.0 ± 0.0 |
| F-r05 | 3 | 4.0 ± 0.5 | -0.9 ± 0.6 | -3.4 ± 3.7 | -2.1 ± 0.9 | -0.1 ± 0.2 |
| N-r05 | 3 | 0.0 ± 0.0 | 1.2 ± 1.8 | -0.3 ± 0.2 | -0.8 ± 1.0 | 0.1 ± 0.1 |
| main-r01 | 9 | 0.1 ± 0.1 | 84.6 ± 10.3 | 49.8 ± 24.5 | 19.5 ± 12.0 | 3.0 ± 3.0 |
| main-r05 | 9 | 0.3 ± 0.4 | 97.2 ± 2.6 | 57.9 ± 33.6 | 15.4 ± 10.3 | 1.2 ± 1.3 |
