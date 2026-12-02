from pathlib import Path

from scipy.io import loadmat
import numpy as np
import zipfile

from src.config import DB1_DIR, DB8_DIR, DOWNLOAD_DIR

def load_mat_data(path):
    """Load a .mat file as {variable_name: np.ndarray}"""
    raw = loadmat(path)
    data = {}
    for key, value in raw.items():
        if key.startswith("__"):
            continue
        value = np.asarray(value)
        if value.ndim == 2 and 1 in value.shape:
            value = value.ravel()
        data[key] = value
    return data

def describe(path):
    """Print variable names, shapes and dtypes of a .mat file (quick inspection)."""
    for key, value in load_mat_data(path).items():
        print(f"{key:15s} {str(value.shape):18s} {value.dtype}")

def load_db1_session(path):
    """NinaPro DB1, one session

    Returns
    -------
    """
    d = load_mat_data(DB1_DIR / path)
    subject = d["subject"]
    exercise = d["exercise"]
    emg = d["emg"]
    stimulus = d["stimulus"] 
    glove = d["glove"]
    restimulus = d["restimulus"]
    repetition = d["repetition"]
    rerepetition = d["rerepetition"]
    
    return subject, exercise, stimulus, emg, glove, restimulus, repetition, rerepetition


def unzip(zip_dir, data_dir):
    data_dir.mkdir(exist_ok=True)

    for zip_path in sorted(zip_dir.glob("*.zip")):
        with zipfile.ZipFile(zip_path, "r") as archive:
            archive.extractall(data_dir)

        print(f"Extracted {zip_path.name}")

    