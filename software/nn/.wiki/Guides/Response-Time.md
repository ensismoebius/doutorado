# Response time on the Raspberry Pi 3

## The problem

A deeper autoencoder may build a better feature vector and still be useless, if the device that opens
the door takes ten seconds to answer. The models have to run on a **Raspberry Pi 3 Model B or B+**
(4 ARMv8 cores at 1.2 or 1.4 GHz, 1 GB) and answer **within 2 s**, counted from the end of the
recording to the decision (author's requirement, 2026-12-26, stated before any measurement).

A count of operations does not settle it. It says that the largest network of the grid costs less than
the longest wavelet filter, not how many milliseconds either takes on that processor.

## What one attempt is

```
end of the            feature vector              network                comparison
recording ──────────► handcrafted, PCA or ──────► DSNN or its ─────────► cosine with the ──► accept or
                      encoder of an autoencoder   non-spiking twin       enrolled vector     reject
          └───────────────────────── this sum has to be at most 2 s ─────────────────────────┘
```

The decoder of an autoencoder exists for the training only, so it is not in the sum.

| Source | What the extractor runs on |
|---|---|
| voice, EEG | that signal |
| early fusion | one signal: the voice followed by the EEG |
| late fusion | the voice and the EEG, one after the other: two vectors |

The early fusion hides a cost. The DTWPT pads its signal to a power of two, and on BIOMEX-DB the voice
alone (44,100 samples) fits in 65,536 while voice and EEG together (72,772) need 131,072: twice the work.

## How it is measured

`thesis_response_time` (`src/experiments/thesis/tools/`) runs the code of the experiments, one attempt at a
time, on one core. It needs no database and no trained weights: every layer is dense, so the time depends
on the sizes and not on the values. Its signals are synthetic, with the length of the real recordings
(`results/thesis/base_facts.csv`); no volunteer's data goes to the device.

```bash
# the address, user and password of the device, once (kept outside the repository)
software/command_center/run.sh config --raspberry
# from software/nn: compile for the device (docker), copy, measure, report
~/.venv/bin/python scripts/pipeline/thesis/15_thesis_response_time.py --build --measure
~/.venv/bin/python scripts/pipeline/thesis/15_thesis_response_time.py --measure --missing   # only what is missing or out of date
```

The same, with buttons and a progress bar: the tab "Raspberry Pi" of the command centre.

The report adds the **largest** time of each stage, not the median, and pairs every extractor with the
slowest network. It writes `results/thesis/response_time/response_time.json`;
`14_thesis_autoencoder_choice.py` refuses to choose without it, or while a candidate is over the limit.

## Result

Measured 2026-12-26 on a Raspberry Pi 3 Model B Rev 1.2, all 16 tables in one run of 41 min, 1.2 GHz before and after each one,
at most 68 °C, never slowed down. **Nothing is over the limit.** Slowest whole attempt of each case, in ms:

| base | source | handcrafted | PCA | ANN-AE, 2 to 6 layers | SNN-AE, 2 to 6 layers |
|---|---|---|---|---|---|
| coretto2017 | voice | 280.8 | 33.7 | 34.1 to 38.8 | 35.3 to 41.3 |
| coretto2017 | eegpron | 28.1 | 10.8 | 10.7 to 11.4 | 11.7 to 13.7 |
| coretto2017 | earlypron | 284.1 | 37.8 | 38.0 to 43.1 | 39.0 to 48.2 |
| coretto2017 | latepron | 312.9 | 37.7 | 38.3 to 43.1 | 39.6 to 48.2 |
| biomex2021 | voice | 75.4 | 13.6 | 13.7 to 14.9 | 15.3 to 16.7 |
| biomex2021 | eegpron | 28.9 | 11.3 | 11.8 to 12.2 | 12.9 to 14.4 |
| biomex2021 | earlypron | 140.2 | 17.8 | 18.0 to 19.5 | 19.2 to 23.9 |
| biomex2021 | latepron | 110.4 | 17.8 | 18.4 to 19.5 | 19.8 to 23.9 |

These totals include the slowest network (DSNN, width 256, 2 blocks, T = 32: at most 7.0 ms) and the comparison (under 0.1 ms).
What costs is the wavelet filter bank of the handcrafted extractor, which runs over the whole signal; an autoencoder
reads 256 spectrum values. Four more encoder layers cost at most 9.2 ms, so the time does not limit the depth.

## Pitfalls

- **Looking at the device while it measures spoils the measurement.** The largest time is the one that counts, and an `ssh`
  connection takes processor time: in the first measurement one handcrafted vector took 389 ms with a median of 238 ms, while
  the device was being asked every few seconds how far it was. That measurement was thrown away. The program now says how far it
  is through the connection that started it, and the script writes that to `out/build/raspberry-pi3/progress.json`: read that file.

- **A weak power supply slows the device down without an error.** The processor drops its clock and every
  time grows. The script records `vcgencmd get_throttled` before and after each table and warns when one of
  its lowest four bits is set. The higher bits only say that it happened since the last start.
- **Not in the sum:** reading the last block of sound from the driver, and any filter applied to the EEG after the
  recording ends. Both belong to the acquisition system, which the thesis does not define. Loading the program and
  the weights happens once, before the first attempt.
- The program is compiled without link-time optimisation, which can only make these times larger.
