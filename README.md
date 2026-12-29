# EEG burst-suppression detection

Python code that segments an EEG recording into bursts and suppressions, tracks the burst-suppression ratio (BSR) over time, and marks burst-suppression episodes. It reads a single recording in WFDB format.

> **Work in progress.** This is research code. The detection thresholds have not been validated against expert annotations, and nothing here is clinical guidance.

Burst suppression is an EEG pattern in which high-voltage bursts alternate with periods of low-voltage suppression. It appears in deep coma, including after cardiac arrest, and analysing it starts with knowing where the bursts are.

## Method

The current implementation is in [`EEG_Burst_Research/load_data.ipynb`](EEG_Burst_Research/load_data.ipynb).

1. **Load.** Read the signal file (`.mat`) and its WFDB header (`.hea`).
2. **Preprocess.** Resample to 200 Hz, band-pass from 0.5 to 50 Hz, notch at 60 Hz, and convert to a longitudinal bipolar montage.
3. **Normalize.** Take a robust z-score per channel, using the median and the median absolute deviation.
4. **Label each channel.** Estimate the local variance recursively with a forgetting time of 0.1047 s. A sample is a burst when that variance is at or above a threshold θ.
5. **Vote across channels.** A sample is a global suppression when at least 60% of channels are suppressed. Suppressions shorter than 0.5 s are relabelled as burst.
6. **BSR.** The fraction of suppressed samples in the trailing 60 s. A window that contains artifact is left undefined.
7. **Episodes.** Windows with a BSR of at least 0.5 are marked as burst suppression. Episodes separated by 1 s or less are merged, and episodes shorter than 5 s are dropped.
8. **Plot.** The bipolar EEG with the burst and suppression labels, the BSR trace and artifact shading.

The segmentation follows the local-variance thresholding approach described by Westover et al. (2013). The BSR and episode rules follow Zhan (2018).

## Open question: the threshold

The notebook compares two ways to set θ: a fixed value of 1.75 taken from the literature, and a data-driven value on the normalized signal. Which one is better is not settled, and neither has been checked against expert labels yet.

## Files

| Path | Contents |
| --- | --- |
| `EEG_Burst_Research/load_data.ipynb` | Current implementation: preprocessing, labelling, BSR, episodes, artifact masking and plots. |
| `EEG_Burst_Research/eeg_burst_detection.py` | An earlier script version of the pipeline with a simpler amplitude threshold. It expects the record `0284_005_008_EEG` in the working directory. |
| `EEG_Burst_Research/load_preprocess.ipynb` | The first Python port of the MATLAB pipeline this work started from. Kept for reference. |
| `EEG_Burst_Research/visualization.ipynb` | Raw EEG plots, spectrograms and artifact exploration with MNE and YASA. |

## Data

The notebooks were developed on recordings from the I-CARE database. A few of them are in this repository: signal files in `EEG_Burst_Research/eeg_mat/` and headers in `EEG_Burst_Research/eeg_hea/`. See [the dataset's page](https://physionet.org/content/i-care/) for its terms, and cite the database if you use them (reference below).

The artifact mask comes from a separate label set that is not included; without it, pass `artifact_mask=None`.

## Run it

```bash
pip install -r requirements.txt
jupyter notebook EEG_Burst_Research/load_data.ipynb
```

## Limits

- The thresholds are unvalidated, as described above.
- The notch filter is fixed at 60 Hz. Recordings made on 50 Hz mains need the utility frequency from the header instead.
- The labelling loop is written for clarity, not speed.
- There are no automated tests yet.

## References

- Westover MB, et al. Real-time segmentation of burst suppression patterns in critical care EEG monitoring. *Journal of Neuroscience Methods*, 2013. [doi:10.1016/j.jneumeth.2013.07.003](https://doi.org/10.1016/j.jneumeth.2013.07.003)
- Zhan T. *Investigating EEG burst suppression for coma outcome prediction.* M.Eng. thesis, Massachusetts Institute of Technology, 2018. [hdl.handle.net/1721.1/119913](https://hdl.handle.net/1721.1/119913)
- Amorim E, Zheng W-L, Ghassemi MM, et al. The International Cardiac Arrest Research Consortium Electroencephalography Database. *Critical Care Medicine*, 2023. [doi:10.1097/CCM.0000000000006074](https://doi.org/10.1097/CCM.0000000000006074)
