import numpy as np
from scipy.ndimage import convolve1d


def preprocess_emg(
    emg,
    stimulus,
    repetition,
    mov_mean_length=25
):
    """
    Preprocess NinaPro DB1 EMG signals.

    - Segment the signal into movement trials.
    - Exclude resting periods.
    - Compute the EMG envelope using a moving average.

    Parameters
    ----------
    emg : np.ndarray
        EMG signals (n_samples, n_channels).
    stimulus : np.ndarray
        Corrected movement labels (restimulus).
    repetition : np.ndarray
        Corrected repetition labels (rerepetition).
    mov_mean_length : int
        Moving average window length in samples.

    Returns
    -------
    emg_windows : list
        Segmented EMG trials before smoothing.
    emg_envelopes : list
        Segmented EMG trials after smoothing.
    """

    stimulus = np.asarray(stimulus).ravel()
    repetition = np.asarray(repetition).ravel()

    n_stimuli = 12
    n_repetitions = 10

    mov_mean_weights = (
        np.ones(mov_mean_length) / mov_mean_length
    )

    emg_windows = [
        [None for r in range(n_repetitions)]
        for s in range(n_stimuli)
    ]

    emg_envelopes = [
        [None for r in range(n_repetitions)]
        for s in range(n_stimuli)
    ]

    for s in range(n_stimuli):
        for r in range(n_repetitions):

            idx = np.logical_and(
                stimulus == s + 1,
                repetition == r + 1
            )

            trial = emg[idx, :]

            if len(trial) == 0:
                raise ValueError(
                    f"Missing trial: movement {s+1}, "
                    f"repetition {r+1}"
                )

            if not np.isfinite(trial).all():
                raise ValueError(
                    f"Invalid values: movement {s+1}, "
                    f"repetition {r+1}"
                )

            emg_windows[s][r] = trial

            emg_envelopes[s][r] = convolve1d(
                trial,
                mov_mean_weights,
                axis=0
            )

    return emg_windows, emg_envelopes