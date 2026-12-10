# Counter structure and next-bit prediction

Open [the notebook](task4_neural_prng.ipynb) from task4. Install NumPy, SciPy and Matplotlib. Only the final prediction training cell needs PyTorch. Keep TRAIN at its default to reuse the saved generator. Run T7 and T8 after the earlier definitions. On Colab, upload the model directory if the automatic download fails.

## Results

| Generator | Mean structural hit rate | Rejected blocks out of 1,000 | Lag-four next-bit accuracy |
|---|---:|---:|---:|
| MT19937 | 0.0124% | 52 | 50.0257% |
| PCG64 | 0.0124% | 51 | 50.0365% |
| Philox | 0.0114% | 44 | 49.9235% |
| Trained GAN | 99.9834% | 1,000 | 99.9986% |
| Initial GAN | 99.9613% | 1,000 | 99.9988% |
| Rescaled initial network | 99.9730% | 1,000 | 99.9988% |
| RANDU | 0.0127% | 53 | 49.9277% |

The structural summary uses the ten Step 2 seeds, excluding the separate seed 2027 run. The lag-four formula predicts the high bit from two previous values on ten different evaluation streams (odd seeds 401 through 419). These accuracies measure the analytical rule. Learned predictors are evaluated separately.

The trained network retains a strong dependence across counters. Its original adversary only saw words within one counter. RANDU looks ordinary under this particular test despite its known recurrence. A test can miss dependencies outside the structure it targets.

[Primary test](table/task4_structure_test.csv) · [Seed summaries](table/task4_structure_summary.csv) · [Analytical predictions](table/task4_analytical.csv)

![Structural test](figure/task4_structure_test.png)
