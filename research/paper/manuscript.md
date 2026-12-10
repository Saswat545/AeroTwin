# AeroTwin: Physics-guided and uncertainty-aware monitoring of a composite plate under thermal variation and sensor dropout

The follow-up evaluates phase-matched calibration and separate localization methods. [V2 results](../v2_results.md)

## Abstract

We evaluate a CPU-first guided-wave framework on 96 experimental 40 kHz acquisitions from Open Guided Waves #2. The framework combines a temperature-conditioned waveform reference, geometry-gated residual features, an ensemble classifier, split-conformal decision sets, and RAPID imaging. On 30 cooling acquisitions at or below 52 °C, the ensemble reaches binary AUROC 0.958 and macro-F1 0.850. Fixed-reference logistic regression reaches AUROC 1.000 on the same split. Observed conformal coverage is 80% at a nominal 90%, and mean localization error is 149 mm. The ensemble abstains on all 20 high-temperature acquisitions and flags all 16 second-cycle healthy acquisitions at its raw binary threshold. These results expose an operating-condition shift that persists despite temperature-conditioned features.

## 1. Introduction and related work

An ultrasonic pulse can reveal changes inside a composite panel through attenuation, scattering and changes in arrival time. Heating and cooling also alter the waveforms. A detector that sees one temperature trajectory per reference damage condition can learn that trajectory along with its location. We ask whether physical timing constraints, temperature compensation and selective prediction improve robustness over inexpensive statistical baselines on the same measured acquisitions.

The OGW platform and temperature dataset establish the geometry and raw measurements. The dataset paper demonstrates optimal baseline selection and signal stretching. RAPID imaging accumulates path-specific indicators on a planar grid. Split conformal gives prediction sets with finite-sample marginal coverage under exchangeability. AeroTwin combines these techniques and measures their behavior on explicit holdouts. [OGW platform](https://doi.org/10.1177/1475921718817169) · [Temperature dataset study](https://doi.org/10.1038/s41597-019-0208-1) · [RAPID feature study](https://pmc.ncbi.nlm.nih.gov/articles/PMC10707141/) · [Conformal prediction](https://arxiv.org/abs/2107.07511)

## 2. Dataset and protocol

The specimen is a 500 × 500 × 2 mm quasi-isotropic CFRP plate carrying 12 transducers in two parallel rows. D04, D12, D16 and D24 identify disc centers at (65, 400), (195, 330), (335, 260) and (450, 190) mm. Acquisition files contain 66 catch signals sampled at 10 MHz. We select 96 files at 40 kHz by stratified timestamp rank and decimate to 2.5 MHz after anti-alias filtering. [Dataset and geometry](https://doi.org/10.1038/s41597-019-0208-1)

We use 20 warming acquisitions for training, 10 warming acquisitions for conformal calibration, and 30 first-cycle cooling acquisitions for evaluation. Measurements above 52 °C in the first cycles yield a 20-acquisition thermal shift test. The second healthy cycle supplies 16 independent-in-time healthy acquisitions for a false-positive check. All paths from a timestamp remain in the same partition. Each damage location has a single thermal cycle, so test and training terminal conditions share both specimen and damage installation. [Protocol and partition assignments](../experiment_protocol.md)

## 3. Signal model and inference

Let $x_p(t)$ be the observed signal for path $p$, and $\hat{x}_p(t,T)$ a healthy waveform at temperature $T$. The residual is $r_p(t)=x_p(t)-\hat{x}_p(t,T)$. We compare a fixed reference, nearest reference, bounded shift alignment, bounded stretching, and a healthy waveform regression over temperature. For a path of length $d_p$, the physics features include residual energy inside an arrival window $[d_p/6500,\ d_p/600 + 50\ \mu\mathrm{s}]$, with distances in metres and velocities in metres per second. The window is a broad propagation prior.

We aggregate waveform features across all paths and the cross-row subset. The classical ensemble combines logistic regression, random forest and XGBoost probabilities. The binary split-conformal set uses calibration ranks of $1-p(y)$. The reliability rules also consider usable paths, fitted temperature range and estimator disagreement. The 1D CNN comparisons use a shared path encoder with panel-level pooling. The guided variant adds a time-gated residual channel and the ensemble averages three seeds.

For RAPID, define $\rho_p(q)=(\|q-a_p\|+\|q-b_p\|)/\|a_p-b_p\|$ at pixel $q$. Relative intensity sums the path indicators weighted by $\max(0,(1.08-\rho_p(q))/0.08)$. Peak displacement under each single-transducer deletion gives a sensitivity statistic. [Processing and decision rules](../methodology.md)

## 4. Cooling-arm results and ablation

| Variant | Binary AUROC | Macro-F1 |
| --- | ---: | ---: |
| Logistic, fixed reference | 1.000 | 0.850 |
| Random forest, fixed reference | 0.979 | 0.792 |
| XGBoost, fixed reference | 0.896 | 0.669 |
| Logistic, nearest reference | 0.382 | 0.606 |
| Logistic, aligned reference | 0.583 | 0.622 |
| Logistic, stretched reference | 0.528 | 0.665 |
| Logistic, regressed reference | 0.882 | 0.889 |
| Physics-guided logistic | 0.896 | 0.860 |
| AeroTwin ensemble | 0.958 | 0.850 |

Adding the timing gate to the regressed-reference logistic model improved its AUROC from 0.882 to 0.896 while reducing macro-F1. For the ensemble, AUPRC was 0.989, ECE was 0.140, the false-negative rate was 0%, and the false-positive rate at the 0.5 binary cutoff was 100%. The 95% conditional adjacent-pair bootstrap AUROC interval was [0.896, 1.000]. The set retained the correct binary outcome in 80% of acquisitions and the decision rules accepted 96.7% with 17.2% error among accepted decisions. AUROC and threshold error measure different operating properties. The threshold result is especially important because healthy acquisitions account for six of the 30 cooling observations.

The raw 1D CNN obtained AUROC 0.743. Its physics-guided counterpart obtained 0.299, and the guided neural ensemble obtained 0.333 and 80% set coverage. These baselines used the same 20 training acquisitions and a fixed training schedule.

![Measured waveform and evaluation plots](../figures/pilot.png)

## 5. Shift, dropout and localization

The high-temperature holdout had AUROC 0.484 and zero acceptance. All 16 second-cycle healthy observations exceeded the raw binary threshold. Synthetic noise reduced acceptance from 96.7% clean to 60.0% at 10 dB and 0% at 0 dB. Across three randomly sampled six-sensor masks, average AUROC fell to 0.57 with zero acceptance. These abstentions are evidence of a conservative decision mechanism under the selected perturbations. They provide no test of coverage guarantees under shift.

Across 24 damaged cooling acquisitions, the mean RAPID error was 149.0 mm and the median was 97.1 mm. Withholding each location from supervised training gave binary AUROC from 0.72 to 0.89 and mean localization error from 80.4 to 210.4 mm. The transducer layout and fixed ellipse geometry constrain the map and can concentrate evidence away from a disc. [V1 robustness and localization metrics](../results/v1-benchmark.json)

## 6. Computational performance

The nine-model registry occupies about 5.0 MB, including the healthy reference. In the measured Windows CPU run, ensemble probability inference had p95 latency of 20.7 ms and the full diagnosis excluding mapping had p95 latency of 138 ms. Classical comparison and evaluation took 45.6 seconds through the model loop. The physics-guided logistic pipeline exported to a 3.3 kB ONNX graph. On the same feature vector, the native and ONNX predictions agreed at $10^{-5}$ absolute tolerance, with p95 latencies of 1.50 and 0.028 ms. Peak RSS for the extended experiment was approximately 0.70 GB. Timing covers one machine, one benchmark run and the stated model scope. [V1 benchmark measurements](../results/v1-benchmark.json)

## 7. Limitations and conclusion

The cooling test shares the specimen, environmental schedule and damage installation with training. Temperature observations in the conformal split are correlated, and the calibration set has ten acquisitions. The conditional interval cannot estimate performance across different plates or damage installations. The experiment uses reversible surface discs, one carrier and simulated sensor loss. The current dataset has insufficient independent cycles to verify the intended 90% marginal coverage or a deployment-level threshold. The 50 mm localization target also remains unmet.

The study establishes a reproducible measurement-to-replay workflow and quantifies failure under shift. The fixed-reference baseline, insufficient coverage and large localization errors motivate larger independent campaigns before claims about model superiority or operational reliability.

## References

See the [related work](../literature_review.md), [BibTeX bibliography](../references.bib) and [archived dataset collection](https://doi.org/10.6084/m9.figshare.c.4488089.v1).
