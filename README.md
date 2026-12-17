# NX-421 Project 2 — Hand Movement Decoding from Surface EMG

This project was developed for the Neural Signals and Signal Processing course (NX-421) at EPFL. We use surface electromyography (EMG) recordings from the NinaPro datasets to classify finger movements and estimate finger joint angles. The project also investigates how well a model trained on one group of participants generalizes to a new person.

## Project overview

| Part | Dataset | Objective |
| --- | --- | --- |
| 1. Single-subject classification | NinaPro DB1 | Classify 12 finger movements from subject 2 using a random forest. Compare a baseline model with hyperparameter tuning, mutual information feature selection and PCA. |
| 2. Cross-subject classification | NinaPro DB1 | Evaluate generalization across 27 participants using leave-one-subject-out validation. Examine the effect of training-set size and per-subject feature standardization. |
| 3. Joint-angle regression | NinaPro DB8 | Predict five finger joint angles with a multi-output random forest. Evaluate whether temporal context and prediction smoothing improve the estimates. |

## Signal processing

For classification, we segment the EMG recordings into movement trials using the corrected movement and repetition labels. We extract six time-domain features per channel: mean absolute value (MAV), root mean square (RMS), standard deviation (STD), maximum absolute value (MaxAV), waveform length (WL) and slope sign changes (SSC). For regression, we compute features over sliding windows to track changes in joint angles over time.

We evaluate classification with macro-F1, which weights each movement class equally. For regression, we report R², RMSE in degrees and RMSE normalized by each joint’s range of motion.

## Running the notebooks

1. Download [NinaPro DB1](https://ninapro.hevs.ch/instructions/DB1.html) for Parts 1 and 2 and [NinaPro DB8](https://ninapro.hevs.ch/instructions/DB8.html) for Part 3.
2. Update the dataset paths to match your local setup.
3. Run the preprocessing and feature extraction notebooks before the corresponding classification analyses. Run the regression analysis with DB8.

## Authors

Maria Abi Khalil, Perrine Beurier, Arnaud Buehler, Lou Colombiès and Erine Genilloud.
