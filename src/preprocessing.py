import numpy as np
from scipy.ndimage import convolve1d

import numpy as np
import pandas as pd
from scipy.ndimage import convolve1d


def preprocess_emg(
    emg,
    stimulus,
    repetition,
    mov_mean_length=25,
    fs=100
):
    emg = np.asarray(emg, dtype=float)
    stimulus = np.asarray(stimulus).ravel()
    repetition = np.asarray(repetition).ravel()

    if not len(emg) == len(stimulus) == len(repetition):
        raise ValueError("Inconsistent input lengths")

    weights = np.ones(mov_mean_length) / mov_mean_length

    # Recording-level quality control
    faulty_channels = np.where(
        np.ptp(emg, axis=0) == 0
    )[0] + 1

    emg_windows = []
    emg_envelopes = []
    qc_rows = []

    for s in range(1, 13):

        movement_trials = []
        movement_envelopes = []

        for r in range(1, 11):

            idx = np.flatnonzero(
                (stimulus == s) &
                (repetition == r)
            )

            trial = emg[idx, :]
            reason = None

            # Automatic trial rejection
            if len(trial) == 0:
                reason = "Missing trial"

            elif not np.isfinite(trial).all():
                reason = "Non-finite values"

            elif np.any(np.diff(idx) != 1):
                reason = "Non-contiguous trial"

            elif len(trial) < mov_mean_length:
                reason = "Trial too short"

            # Keep or reject trial
            if reason is None:

                envelope = convolve1d(
                    trial, weights, axis=0
                )

                movement_trials.append(trial)
                movement_envelopes.append(envelope)

            else:
                movement_trials.append(None)
                movement_envelopes.append(None)

            # Store trial-level QC results
            qc_rows.append({
                "movement": s,
                "repetition": r,
                "duration": len(trial) / fs,
                "rejected": reason is not None,
                "reason": reason
            })

        emg_windows.append(movement_trials)
        emg_envelopes.append(movement_envelopes)

    trial_qc = pd.DataFrame(qc_rows)

    qc_summary = {
        "total_trials": len(trial_qc),
        "retained_trials": int((~trial_qc["rejected"]).sum()),
        "rejected_trials": int(trial_qc["rejected"].sum()),
        "faulty_channels": faulty_channels.tolist(),
        "trial_details": trial_qc
    }

    return emg_windows, emg_envelopes, qc_summary