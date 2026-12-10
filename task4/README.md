# Task 4 · Neural pseudorandom generators

[Run the notebook](task4_neural_prng.ipynb) · [Step 3 findings](STEP3.md) · [Original plan](IMPLEMENTATION_PLAN.md)

Open the notebook in Colab or start Jupyter in this directory with NumPy, SciPy and Matplotlib installed. Run all cells with the defaults. Colab downloads the saved inputs from GitHub main. If downloads fail, copy model/ and table/ into /content/.

The notebook contains the executable architecture, training and evaluation code. The two NumPy archives in model/ contain layer matrices and biases. The initial archive supplies both untrained controls. T3 rescales its final layer in memory for the matched-scale control.

The default run uses the saved generator, recomputes statistical tests and analytical forecasts, and rebuilds the prediction figure from saved per-seed scores. Predictor weights are unavailable. Optional training requires PyTorch. Use a separate copy because TRAIN=True replaces generator artifacts and REFIT=True regenerates prediction results.

## Reading the results

- [General tests](table/task4_multiseed_summary.csv) pool six rejection rates descriptively. The separate flagged_confirmatory field reports the RANDU plane diagnostic.
- [Prediction scores](table/task4_predictor_summary.csv) describe variation across ten predictor test seeds. The RANDU recurrence reached 100%. Both MLPs stayed near chance, illustrating a limitation of these learned tests.
- We dropped the planned direct comparison with the GAN adversary. It minimizes absolute error within one counter. The new predictors classify the next high bit across the output stream. The small MLP shares that classification task with the large MLP.

## Step 4 · CPU speed

[Seven timings per configuration](table/task4_speed.csv) · [Slide figure](figure/task4_slide_speed.pdf)

On Apple M2, generating one million uint32 values with default thread settings took 3.73 ms for PCG64 and 2.47 s for the trained network (median of seven calls). T9 documents the protocol and implementation limits.

## Step 5 · History and machine learning

[Timeline with sources](table/task4_timeline.csv) · [Discussion and bibliography in T10](task4_neural_prng.ipynb)

Parallel simulation motivated Random123. Later training systems adapted how they allocate and reproduce streams. T10 examines JAX partitioning, PyTorch CUDA graph replay and FlashAttention dropout alongside our neural prediction results. The original plan records preliminary hypotheses. Use T10 for the final interpretation.
