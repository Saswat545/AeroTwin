# Pilot experiment protocol

## Experimental records

The 40 kHz subset samples the middle of eight equal index bins per thermal arm. The archive directories contain 322 healthy and 161 per-damage timestamps. The first two healthy arms represent cycle 1, and the latter two represent cycle 2. The damage archives each contain one warming and cooling cycle. Arm boundaries are timestamp-rank approximations based on the published profiles. The average of the two plate surface probes supplies measured temperature. [Dataset paper](https://doi.org/10.1038/s41597-019-0208-1)

All selected files contain one orientation per unordered sensor pair. Each catch array provides 66 × 13,108 samples at 10 MS/s. Polyphase filtering resamples to 2.5 MS/s and 3,277 samples. The acquisition timestamp in the directory name identifies all co-recorded paths. Every selected file is validated against its ZIP CRC and the source manifest records SHA-256. [Input manifest](../data/manifests/ogw2-40khz.json)

## Partitions

| Partition | Rule | Acquisitions |
| --- | --- | ---: |
| Training | Warming arm, first cycle, at most 52 °C, excluding calibration | 20 |
| Conformal calibration | Every third eligible warming record starting at index 1 for each class | 10 |
| Cooling evaluation | Cooling arm, first cycle, at most 52 °C | 30 |
| Temperature shift | First cycle records above 52 °C in either arm | 20 |
| Healthy cycle 2 | Entire sampled second intact cycle | 16 |

Keep paths from the same acquisition together. Fit the healthy reference with the four training acquisitions tagged Undamaged. Fit the estimators with the 20 training acquisitions. Fix the split and hyperparameters in code and use the same partitions for all candidates. For unseen-position evaluation, remove that damage position from training and fit binary logistic regression on the remaining damage positions and healthy acquisitions. Evaluate the held-out position against the healthy cooling observations.

## Robustness and reporting

Add independent Gaussian noise per acquired path at exact realized L2 SNR of 30, 20, 10 or 0 dB before bandpass. For each dropout count, sample three sensor masks with a fixed RNG seed. A disabled transducer removes every path incident on it. Measure ranking, threshold error rates, calibration error, prediction-set coverage and acceptance. The raw 0.5 threshold metrics are meaningful only in their stated operating context.

Compute the conditional AUROC interval using 500 within-label bootstraps of adjacent cooling acquisitions in pairs. Each resample reuses the available cycles. An independent-cycle or independent-panel interval would require additional experimental units. Localization error includes all damaged cooling acquisitions regardless of reliability status, and the map records relative intensity normalized per acquisition.
