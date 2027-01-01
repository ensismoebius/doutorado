"""Shared scale and base facts (NOT experiment parameters).

Single home for frequency-scale bin counts and dataset Nyquist frequencies
used across thesis table builders, analysis scripts, and figure scripts.
"""

import pathlib
import sys

_LIB_DIR = pathlib.Path(__file__).resolve().parent
if str(_LIB_DIR) not in sys.path:
    sys.path.insert(0, str(_LIB_DIR))
import thesis_parameters as _tp  # noqa: E402

_PARAMS = _tp.load()
SCALE_BINS = {
    "bark": _PARAMS.get("experiment.dtwpt.bark_bins"),
    "mel": _PARAMS.get("experiment.dtwpt.mel_bins"),
}
CORETTO_VOICE_RATE_HZ = 44100.0
CORETTO_EEG_RATE_HZ = 1024.0
CORETTO_WINDOW_SECONDS = 4
CORETTO_EEG_CHANNELS = 6
CORETTO_EEG_SAMPLES_PER_CHANNEL = 4096
NYQUIST_HZ = {
    "voice": CORETTO_VOICE_RATE_HZ / 2.0,
    "eegpron": CORETTO_EEG_RATE_HZ / 2.0,
    "eegimag": CORETTO_EEG_RATE_HZ / 2.0,
}
