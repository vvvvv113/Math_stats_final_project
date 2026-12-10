# Counter structure and next-bit prediction

The default notebook run reads saved predictor scores. Only optional training needs PyTorch. We dropped the planned direct comparison with the training adversary because its within-counter absolute error and next-bit classification accuracy measure different tasks. Both MLP widths use the same next-bit target.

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

## Held-out prediction results

Mean next-bit accuracy over ten seeds. Each seed contributes 131,056 predictions. The shuffled model trains and evaluates on independently permuted streams.

| Generator | Majority | Lag 4 | MLP 16 | MLP 256 | MLP 256 shuffled | RANDU formula |
|---|---|---|---|---|---|---|
| MT19937 | 49.9624% | 50.0257% | 50.0034% | 49.9193% | 49.9332% | — |
| PCG64 | 50.0044% | 50.0365% | 50.0340% | 50.0005% | 50.0214% | — |
| Philox | 50.0066% | 49.9235% | 49.9601% | 50.0813% | 50.0066% | — |
| GAN (trained) | 50.8428% | 99.9986% | 99.6706% | 99.6310% | 50.4796% | — |
| GAN (untrained) | 50.2819% | 99.9988% | 99.6923% | 99.8206% | 49.9584% | — |
| Random net (same scale) | 49.8621% | 99.9988% | 99.3603% | 99.8205% | 49.9120% | — |
| RANDU | 50.0754% | 49.9277% | 49.9558% | 50.0262% | 50.0589% | 100.0000% |

The trained GAN remains predictable at both widths. Shuffling brings performance close to chance, supporting dependence on sequence order. The RANDU recurrence predicts perfectly, while neither MLP reliably recovers it here. Failure of a learned predictor alone cannot establish randomness.

[Per-seed results](table/task4_predictor_results.csv) · [Summary](table/task4_predictor_summary.csv) · [PDF](figure/task4_predictor_accuracy.pdf)

![Accuracy across seeds](figure/task4_predictor_accuracy.png)
