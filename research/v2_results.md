# AeroTwin V2 benchmark results

V2 used 285 real 40 kHz acquisitions from Open Guided Waves #2. The final comparison reserves 45 additional cooling acquisitions for calibration and evaluates 46 other cooling acquisitions, including all 30 in the published V1 cooling test. Three planned D12 cooling files timed out and were omitted before evaluation. [Protocol](v2_protocol.md) · [Pinned source manifest](../data/manifests/ogw2-v2.json) · [Full benchmark](../frontend/public/replay/benchmark.json)

## Localization

Mean Euclidean error in millimetres over the damaged observations in each cooling split.

| Method | All 37 damaged acquisitions | Original 24 | Additional 13 |
| --- | ---: | ---: | ---: |
| V1 RAPID | 151.5 | 149.0 | 156.2 |
| V2 path-normalized RAPID | 185.5 | 201.1 | 156.7 |
| V2 coordinate regression | **20.6** | **17.5** | **26.3** |
| V2 known-site classification | 16.4 | 12.7 | 23.4 |

Coordinate regression predicted coordinates within 50 mm for 36 of 37 held-out acquisitions at the four positions represented during training. Its median error was 19.8 mm. The known-site model chooses among four fixed candidate positions. With one location omitted from fitting, coordinate-regression mean errors were 357.4, 121.5, 191.4 and 333.9 mm for D04, D12, D16 and D24 respectively. The improvement applies to repeated observations at trained sites. Path normalization alone increased overall RAPID error.

## Coverage and acceptance

| Detector and calibration | Covered outcomes on the same 46 acquisitions | Accepted decisions | Error among accepted |
| --- | ---: | ---: | ---: |
| V1 fixed-reference logistic | 37/46 (80.4%) | 42/46 (91.3%) | 11.9% |
| V1 ensemble | 37/46 (80.4%) | 43/46 (93.5%) | 18.6% |
| V2 binary detector, warming calibration | 35/46 (76.1%) | 42/46 (91.3%) | 19.0% |
| V2 binary detector, cooling calibration | **46/46 (100%)** | 27/46 (58.7%) | 0/27 (0%) |

The matched-phase calibrator covered all 9 healthy and 37 damaged outcomes at nominal 90% and increased mean set size to 1.41 labels. Its raw 0.5 detector threshold flagged all nine healthy cooling records. The selective decision rule uses the prediction set and guards, so coverage, acceptance, and raw threshold error describe different outcomes. The V2 detector achieved 0.913 AUROC on the expanded test and 0.993 on the original 30. The fixed-reference logistic baseline reached 1.000 on both. Empirical coverage comes from correlated acquisitions on one plate and one cycle per damage position.

## Environmental shift and robustness

The prediction set covered 31/51 (60.8%) hot observations and 38/48 (79.2%) observations from the second healthy cycle. The thermal guard abstained on all hot observations. Six second-cycle observations were accepted and all six were false damage decisions. This separates the improvement in matched coverage from reliability under shift.

The archived benchmark contains shared noise draws and sensor-dropout masks for V1 fixed logistic, V1 ensemble and V2, plus per-site errors and CPU timings. End-to-end V2 diagnosis without maps was 125 ms p95 in this run. [Benchmark data](../frontend/public/replay/benchmark.json)
