#!/usr/bin/env python3
"""
import_mat_dataset_to_sqlite.py

Import EEG and Audio data from the Imagined Speech dataset into SQLite
according to the requested schema (per-channel EEG BLOBs, audio BLOBs).

Usage:
    python3 scripts/data/import_mat_dataset_to_sqlite.py <dataset_root> <output_db>

This script expects the .mat files organized per-subject under folders
S01..S15 with files named `SXX_EEG.mat` and `SXX_Audio.mat`.

Notes:
- Uses METADATA constants: 6 channels, 4096 EEG samples per channel,
  audio 176400 samples per trial.
- Stores per-channel arrays as raw float32 BLOBs (the .mat holds float64; C++ reads `float`), no compression.
"""
import os
import re
import sys
import sqlite3
from scipy.io import loadmat
import numpy as np
from tqdm import tqdm

# Channel order from METADATA
CHANNELS = ['F3', 'F4', 'C3', 'C4', 'P3', 'P4']
EEG_SR = 1024
EEG_DURATION_S = 4
EEG_CHANNELS = 6
EEG_SAMPLES_PER_CHANNEL = EEG_SR * EEG_DURATION_S  # 4096
EEG_SIGNAL_COLUMNS = EEG_SAMPLES_PER_CHANNEL * EEG_CHANNELS  # 24576

AUDIO_SR = 44100
AUDIO_DURATION_S = 4
AUDIO_SAMPLES = AUDIO_SR * AUDIO_DURATION_S  # 176400


# Allowed names (from include/nn/dataLoaders/10.1117/schema/NAMES.hpp)
ALLOWED_MODALITIES = {"Imagined", "Pronounced"}
MODALITY_CODE_MAP = {1: "Imagined", 2: "Pronounced"}
# stimulus code -> name map (1-based codes)
STIMULUS_CODE_MAP = {
    1: "A",
    2: "E",
    3: "I",
    4: "O",
    5: "U",
    6: "Arriba",
    7: "Abajo",
    8: "Adelante",
    9: "Atras",
    10: "Derecha",
    11: "Izquierda",
}
ALLOWED_STIMULI = set(STIMULUS_CODE_MAP.values())


def create_schema(conn):
    c = conn.cursor()
    # subjects
    c.execute("""
    CREATE TABLE IF NOT EXISTS subject (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        subject_name TEXT UNIQUE
    );
    """)
    # modalities
    c.execute("""
    CREATE TABLE IF NOT EXISTS modalities (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        name TEXT UNIQUE
    );
    """)
    # stimulus
    c.execute("""
    CREATE TABLE IF NOT EXISTS stimulus (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        name TEXT UNIQUE
    );
    """)
    # trial
    c.execute("""
    CREATE TABLE IF NOT EXISTS trial (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        subject_id INTEGER,
        modality_id INTEGER,
        stimulus_id INTEGER,
        eeg_sample_count INTEGER,
        audio_sample_count INTEGER,
        original_row INTEGER,
        FOREIGN KEY(subject_id) REFERENCES subject(id),
        FOREIGN KEY(modality_id) REFERENCES modalities(id),
        FOREIGN KEY(stimulus_id) REFERENCES stimulus(id)
    );
    """)
    # eeg_samples: per-trial, per-channel blobs - NO COMPRESSION for faster I/O
    c.execute("""
    CREATE TABLE IF NOT EXISTS eeg_samples (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        trial_id INTEGER,
        F3 BLOB,
        F4 BLOB,
        C3 BLOB,
        C4 BLOB,
        P3 BLOB,
        P4 BLOB,
        blink INTEGER,
        FOREIGN KEY(trial_id) REFERENCES trial(id)
    );
    """)
    # audio_samples - NO COMPRESSION for faster I/O
    c.execute("""
    CREATE TABLE IF NOT EXISTS audio_samples (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        trial_id INTEGER,
        samples BLOB,
        audio_row INTEGER,
        FOREIGN KEY(trial_id) REFERENCES trial(id)
    );
    """)
    # Disable SQLite compression for this database
    c.execute("PRAGMA journal_mode=WAL;")
    c.execute("PRAGMA synchronous=NORMAL;")
    c.execute("PRAGMA cache_size=10000;")
    c.execute("PRAGMA mmap_size=268435456;")  # 256MB memory-mapped I/O
    # simple indexes
    c.execute("CREATE INDEX IF NOT EXISTS idx_trial_subject ON trial(subject_id);")
    c.execute("CREATE INDEX IF NOT EXISTS idx_eeg_trial ON eeg_samples(trial_id);")
    c.execute("CREATE INDEX IF NOT EXISTS idx_audio_trial ON audio_samples(trial_id);")
    conn.commit()


def get_or_create_subject(conn, name):
    c = conn.cursor()
    c.execute("INSERT OR IGNORE INTO subject(subject_name) VALUES (?)", (name,))
    conn.commit()
    c.execute("SELECT id FROM subject WHERE subject_name=?", (name,))
    return c.fetchone()[0]


def get_or_create_modality(conn, name):
    if name is None:
        return None
    if name not in ALLOWED_MODALITIES:
        raise ValueError(f"Modality '{name}' is not allowed")
    c = conn.cursor()
    c.execute("INSERT OR IGNORE INTO modalities(name) VALUES (?)", (name,))
    conn.commit()
    c.execute("SELECT id FROM modalities WHERE name=?", (name,))
    return c.fetchone()[0]


def get_or_create_stimulus(conn, name):
    if name is None:
        return None
    if name not in ALLOWED_STIMULI:
        raise ValueError(f"Stimulus '{name}' is not allowed")
    c = conn.cursor()
    c.execute("INSERT OR IGNORE INTO stimulus(name) VALUES (?)", (name,))
    conn.commit()
    c.execute("SELECT id FROM stimulus WHERE name=?", (name,))
    return c.fetchone()[0]


def prepopulate_modalities_and_stimuli(conn, subject_list):
    # ensure subject rows, modality rows and stimulus rows exist
    for s in subject_list:
        get_or_create_subject(conn, s)
    for m in sorted(ALLOWED_MODALITIES):
        get_or_create_modality(conn, m)
    for name in sorted(ALLOWED_STIMULI):
        get_or_create_stimulus(conn, name)


def serialize_array(arr: np.ndarray) -> sqlite3.Binary:
    # Store numeric arrays as float32 to match C++ `float` (4 bytes)
    # and reduce DB size compared to float64.
    a = np.asarray(arr, dtype=np.float32)
    return sqlite3.Binary(a.tobytes())


def _find_subject_mat_files(subject_path):
    eeg_file = None
    audio_file = None
    for f in os.listdir(subject_path):
        if f.endswith('_EEG.mat'):
            eeg_file = os.path.join(subject_path, f)
        if f.endswith('_Audio.mat'):
            audio_file = os.path.join(subject_path, f)
    return eeg_file, audio_file


def _named(codes, code, what, where):
    """The name of a code, read from the paper's table (Pressel Coretto et al. 2017, sec. 2.3), which counts from 1."""
    if code not in codes:
        raise ValueError(f"unknown {what} code {code} ({where})")
    return codes[code]


def _insert_trial_rows(conn, cur, eeg_arr, n_eeg_rows, subj_id, subject_name):
    # First pass: insert trial rows only (map row_idx -> trial_id)
    eeg_row_to_trial = {}
    for row_idx in range(n_eeg_rows):
        row = eeg_arr[row_idx]
        mode_code = int(row[EEG_SIGNAL_COLUMNS])
        stim_code = int(row[EEG_SIGNAL_COLUMNS + 1])

        modality_name = _named(MODALITY_CODE_MAP, mode_code, "modality", f"{subject_name}, EEG row {row_idx}")
        stimulus_name = _named(STIMULUS_CODE_MAP, stim_code, "stimulus", f"{subject_name}, EEG row {row_idx}")

        modality_id = get_or_create_modality(conn, modality_name)
        stimulus_id = get_or_create_stimulus(conn, stimulus_name)

        # insert trial row only (eeg samples and blink will be inserted in second pass)
        cur.execute(
            "INSERT INTO trial(subject_id, modality_id, stimulus_id, eeg_sample_count, audio_sample_count, original_row) VALUES (?, ?, ?, ?, ?, ?)",
            (subj_id, modality_id, stimulus_id, EEG_SAMPLES_PER_CHANNEL, None, row_idx)
        )
        trial_id = cur.lastrowid
        eeg_row_to_trial[row_idx] = trial_id
    conn.commit()
    return eeg_row_to_trial


def _insert_eeg_sample_rows(conn, cur, eeg_arr, n_eeg_rows, eeg_row_to_trial):
    # Second pass: insert eeg_samples rows using existing trial ids
    for row_idx in range(n_eeg_rows):
        row = eeg_arr[row_idx]
        signal = row[:EEG_SIGNAL_COLUMNS]
        blink_flag = int(row[EEG_SIGNAL_COLUMNS + 2])
        trial_id = eeg_row_to_trial[row_idx]

        # extract per-channel signals — channels concatenated sequentially
        channel_blobs = {}
        for ch_idx, ch_name in enumerate(CHANNELS):
            start = ch_idx * EEG_SAMPLES_PER_CHANNEL
            stop = start + EEG_SAMPLES_PER_CHANNEL
            ch_arr = signal[start:stop]
            channel_blobs[ch_name] = serialize_array(ch_arr)

        cur.execute(
            "INSERT INTO eeg_samples(trial_id, F3, F4, C3, C4, P3, P4, blink) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (
                trial_id,
                channel_blobs['F3'],
                channel_blobs['F4'],
                channel_blobs['C3'],
                channel_blobs['C4'],
                channel_blobs['P3'],
                channel_blobs['P4'],
                blink_flag,
            ),
        )
    conn.commit()


def _first_eeg_row(refs, modes, subject_name):
    """Whether the recordings' EEG rows are counted from 0 or from 1.

    The dataset's description says only "the row inside SXX_EEG.mat". A wrong guess would give each voice the EEG of the
    trial beside it, with nothing to show for it. The data settle it: every spoken trial has one recording, and a set of
    rows cannot be equal to itself moved by one, so at most one of the two counts fits.
    """
    spoken = {i for i, mode in enumerate(modes) if MODALITY_CODE_MAP[mode] == "Pronounced"}
    for first in (0, 1):
        if len(set(refs)) == len(refs) and {r - first for r in refs} == spoken:
            return first
    raise ValueError(f"{subject_name}: the {len(refs)} recordings do not name exactly the {len(spoken)} spoken EEG rows")


def _insert_audio_rows(conn, cur, audio_file, subject_name, eeg_arr, eeg_row_to_trial):
    """Each recording belongs to the EEG row it names: a spoken trial with the same word."""
    audio_arr = loadmat(audio_file).get('Audio')
    if audio_arr is None:
        raise ValueError(f"Audio variable not found in {audio_file}")
    refs = [int(r) for r in audio_arr[:, AUDIO_SAMPLES + 1]]
    first = _first_eeg_row(refs, [int(m) for m in eeg_arr[:, EEG_SIGNAL_COLUMNS]], subject_name)
    for arow_idx, arow in enumerate(audio_arr):
        where = f"{subject_name}, audio row {arow_idx}"
        eeg_row = refs[arow_idx] - first
        said = _named(STIMULUS_CODE_MAP, int(arow[AUDIO_SAMPLES]), "stimulus", where)
        asked = STIMULUS_CODE_MAP[int(eeg_arr[eeg_row][EEG_SIGNAL_COLUMNS + 1])]
        if said != asked:
            raise ValueError(f"{where} says {said} and its EEG row {eeg_row} says {asked}")
        trial_id = eeg_row_to_trial[eeg_row]
        cur.execute("UPDATE trial SET audio_sample_count=? WHERE id=?", (AUDIO_SAMPLES, trial_id))
        cur.execute(
            "INSERT INTO audio_samples(trial_id, samples, audio_row) VALUES (?, ?, ?)",
            (trial_id, serialize_array(arow[:AUDIO_SAMPLES]), arow_idx),
        )
    conn.commit()


def process_subject(conn, subject_path, subject_name):
    # Load EEG and Audio .mat files
    eeg_file, audio_file = _find_subject_mat_files(subject_path)
    if not eeg_file:
        raise ValueError(f"no {subject_name}_EEG.mat in {subject_path}")
    if not audio_file:
        raise ValueError(f"no {subject_name}_Audio.mat in {subject_path}")
    # load
    eeg_mat = loadmat(eeg_file)
    eeg_arr = eeg_mat.get('EEG')
    if eeg_arr is None:
        raise ValueError(f"EEG variable not found in {eeg_file}")

    # eeg_arr expected shape (n_rows, eegTotalColumns)
    n_eeg_rows = eeg_arr.shape[0]

    subj_id = get_or_create_subject(conn, subject_name)
    cur = conn.cursor()

    eeg_row_to_trial = _insert_trial_rows(
        conn, cur, eeg_arr, n_eeg_rows, subj_id, subject_name)
    _insert_eeg_sample_rows(conn, cur, eeg_arr, n_eeg_rows, eeg_row_to_trial)
    _insert_audio_rows(conn, cur, audio_file, subject_name, eeg_arr, eeg_row_to_trial)

    return n_eeg_rows


def main():
    if len(sys.argv) != 3:
        print("Usage: python3 scripts/data/import_mat_dataset_to_sqlite.py <dataset_root> <output_db>",
              file=sys.stderr)
        sys.exit(1)
    root, db_path = sys.argv[1:3]
    if os.path.exists(db_path):
        sys.exit(f"REFUSED: {db_path} already exists; importing again would store every trial twice. "
                 "Move it away first if you want to build it again.")
    subject_dirs = sorted(d for d in os.listdir(root) if os.path.isdir(os.path.join(root, d)) and re.fullmatch(r"S\d\d", d.upper()))
    if not subject_dirs:
        sys.exit(f"REFUSED: {root} has no folder S01, S02, ... with the .mat files")
    # Written beside the final name and renamed at the end: an import that stops half way leaves no base that looks whole.
    partial = f"{db_path}.partial"
    if os.path.exists(partial):
        os.remove(partial)
    os.makedirs(os.path.dirname(os.path.abspath(db_path)), exist_ok=True)
    conn = sqlite3.connect(partial)
    create_schema(conn)
    # Prepopulate subjects, modalities and stimulus tables to enforce ordering
    prepopulate_modalities_and_stimuli(conn, subject_dirs)
    for subj in tqdm(subject_dirs, desc='Subjects'):
        try:
            process_subject(conn, os.path.join(root, subj), subj)
        except Exception as e:
            conn.close()
            sys.exit(f"FAILED at {subj}: {e}. Nothing was written to {db_path}.")
    conn.close()
    os.replace(partial, db_path)
    print(f"Finished: {len(subject_dirs)} subjects in {db_path}. Check it with coretto_verify_paper.py and coretto_verify_mirror.py.")


if __name__ == '__main__':
    main()
