import os
import glob
import wfdb
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def get_ludb_record_ids(root):
    """
    Find all record IDs in a LUDB folder (1.dat, 2.dat, ...).
    """
    dat_files = glob.glob(os.path.join(root, "*.dat"))
    ids = sorted(os.path.splitext(os.path.basename(f))[0] for f in dat_files)
    return ids


def load_ludb_v2_qrs_binary(root):
    """
    Load all LUDB records for lead V2.

    Returns
    -------
    X : np.ndarray, shape [n_records, n_samples]
        Lead V2 signal for each record.
    y : np.ndarray, shape [n_records, n_samples]
        Binary mask per sample: 1 at 'N' (QRS peak) positions, else 0.
    fs : float
        Sampling frequency (should be 500 Hz for LUDB).
    record_ids : list of str
        Record IDs in the same order as X and y.
    """
    record_ids = get_ludb_record_ids(root)

    X_list = []
    y_list = []
    fs = None

    for rid in record_ids:
        rec_path = os.path.join(root, rid)

        # --- load signal ---
        rec = wfdb.rdrecord(rec_path)          # uses rid.dat + rid.hea
        if fs is None:
            fs = rec.fs

        leads = [lead.lower() for lead in rec.sig_name]
        v2_idx = leads.index("v2")            # position of V2

        # rec.p_signal: [n_samples, n_leads]
        sig_v2 = rec.p_signal[:, v2_idx].astype(np.float32)
        n_samples = sig_v2.shape[0]

        # --- build binary mask for QRS peaks ---
        y = np.zeros(n_samples, dtype=np.int8)

        ann = wfdb.rdann(rec_path, extension="v2")
        for s, sym in zip(ann.sample, ann.symbol):
            if sym == "N":                    # QRS / R-peak
                if 0 <= s < n_samples:
                    y[s] = 1

        X_list.append(sig_v2)
        y_list.append(y)

    # LUDB records all have same length, so we can stack
    X = np.stack(X_list, axis=0)  # [n_records, n_samples]
    y = np.stack(y_list, axis=0)  # [n_records, n_samples]

    return X, y, fs, record_ids


def plot_ludb_v2_window(X, y, fs, record_ids,
                        rec_id,
                        t_start=0.0,
                        window_sec=5.0):
    """
    Plot a window of the V2 signal and its QRS labels.

    Parameters
    ----------
    X : np.ndarray, shape [n_records, n_samples]
        Signals from load_ludb_v2_qrs_binary (lead V2).
    y : np.ndarray, shape [n_records, n_samples]
        Binary masks (1 = QRS peak sample, 0 = otherwise).
    fs : float
        Sampling frequency.
    record_ids : list of str
        Record IDs in the same order as X and y.
    rec_id : str or int
        ID of the record to plot (e.g. "1" or 1).
    t_start : float
        Window start time in seconds.
    window_sec : float
        Window length in seconds.
    """

    rec_id = str(rec_id)

    # find index of this record
    try:
        idx = record_ids.index(rec_id)
    except ValueError:
        raise ValueError(f"Record id {rec_id} not found in record_ids")

    sig = X[idx]        # [n_samples]
    labels = y[idx]     # [n_samples]
    n_samples = sig.shape[0]

    # time window -> sample indices
    start_idx = int(t_start * fs)
    end_idx = min(start_idx + int(window_sec * fs), n_samples)

    if start_idx >= n_samples:
        raise ValueError("t_start is beyond signal length")

    t = np.arange(start_idx, end_idx) / fs
    sig_win = sig[start_idx:end_idx]
    lab_win = labels[start_idx:end_idx]

    # positions of QRS (where label == 1)
    qrs_rel_idx = np.where(lab_win == 1)[0]
    qrs_t = t[qrs_rel_idx]

    # plot
    plt.figure(figsize=(10, 3))
    plt.plot(t, sig_win, linewidth=1)
    plt.xlabel("Time [s]")
    plt.ylabel("Amplitude (lead V2)")
    plt.title(f"Record {rec_id} – lead V2, {t_start:.2f}s–{t_start+window_sec:.2f}s")

    # draw QRS markers
    y_min, y_max = sig_win.min(), sig_win.max()
    y_range = y_max - y_min
    text_y = y_max + 0.05 * y_range

    for tt in qrs_t:
        plt.axvline(tt, linestyle="--", alpha=0.5)
        plt.text(tt, text_y, "N", rotation=90,
                 ha="center", va="bottom", fontsize=8)

    plt.tight_layout()
    plt.show()


def save_sample_to_csv(X, y, fs, n_sample, filename="sample_v2.csv"):
    """
    Save one sample (lead V2) to a CSV with time and signal.

    Parameters
    ----------
    X : np.ndarray, shape [N, T]
        Signals (lead V2 for all records).
    y : np.ndarray, shape [N, T]
        Binary labels (not used here, but kept for interface consistency).
    fs : float
        Sampling frequency (e.g. 500 for LUDB).
    n_sample : int
        Index of the sample to save (0-based).
    filename : str
        Output CSV path.
    """
    signal = X[n_sample]        # shape [T]
    T = signal.shape[0]

    time = np.arange(T) / fs    # seconds

    df = pd.DataFrame({
        "time_s": time,
        "signal_v2": signal,
        # if you ever want labels too, uncomment:
        # "label": y[n_sample],
    })

    df.to_csv(filename, index=False)
    print(f"Saved sample {n_sample} to {filename}")
