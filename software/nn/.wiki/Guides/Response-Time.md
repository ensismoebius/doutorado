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
# from software/nn: compile for the device (docker), copy, measure, report
~/.venv/bin/python scripts/pipeline/thesis/15_thesis_response_time.py --build --device <user>@<address>
```

The report adds the **largest** time of each stage, not the median, and pairs every extractor with the
slowest network. It writes `results/thesis/response_time/response_time.json`;
`14_thesis_autoencoder_choice.py` refuses to choose without it, or while a candidate is over the limit.

## Result

The measurement was still running when this page was written (2026-12-26). The tables come with the
commit that adds `results/thesis/response_time/`; until then `14_thesis_autoencoder_choice.py` refuses to choose.

## Pitfalls

- **A weak power supply slows the device down without an error.** The processor drops its clock and every
  time grows. The script records `vcgencmd get_throttled` before and after each table and warns when one of
  its lowest four bits is set. The higher bits only say that it happened since the last start.
- **Not in the sum:** reading the last block of sound from the driver, and any filter applied to the EEG after the
  recording ends. Both belong to the acquisition system, which the thesis does not define. Loading the program and
  the weights happens once, before the first attempt.
- The program is compiled without link-time optimisation, which can only make these times larger.
