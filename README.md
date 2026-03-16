# Audio Signal Analysis in the Time Domain

A Streamlit web application for time-domain analysis of audio signals, built from scratch using NumPy, SciPy, Matplotlib, and Pandas. The project covers the full pipeline from signal framing through frame-level feature extraction, silence detection, voiced/unvoiced classification, fundamental frequency estimation, and clip-level speech/music discrimination.

This is the first part of a two-part audio analysis project. The companion project covers frequency-domain analysis (FFT, spectrogram, cepstrum).

## Core Concepts

### Signal Framing

The audio signal is divided into short overlapping frames (typically 20–40 ms). Within each frame the signal can be treated as approximately stationary, which is the fundamental assumption underlying all time-domain feature extraction.

### Volume and Short-Time Energy (STE)

Volume is the RMS amplitude of a frame; STE is the squared mean — its square:

$$p(n) = \sqrt{\frac{1}{N} \sum_{i=0}^{N-1} s_n^2(i)}, \quad STE(n) = \frac{1}{N} \sum_{i=0}^{N-1} s_n^2(i) = p(n)^2$$

Both are used for silence detection and as inputs to voiced/unvoiced classification.

### Zero-Crossing Rate (ZCR)

ZCR counts how often the signal changes sign within a frame, normalized by frame length:

$$Z(n) = \frac{1}{2N} \sum_{i=1}^{N-1} |\text{sgn}(s_n(i)) - \text{sgn}(s_n(i-1))|$$

Voiced sounds (vowels) have low ZCR; unvoiced fricatives have high ZCR. This makes ZCR a key feature for both voiced/unvoiced classification and speech/music discrimination.

### Autocorrelation and AMDF

Both functions measure the periodicity of a frame — the basis for fundamental frequency estimation.

**Autocorrelation:**

$$R_n(l) = \sum_{i=0}^{N-l-1} s_n(i) \cdot s_n(i+l)$$

**Average Magnitude Difference Function (AMDF):**

$$A_n(l) = \sum_{i=0}^{N-l-1} |s_n(i+l) - s_n(i)|$$

Autocorrelation finds F0 by locating the first strong peak after the initial minimum. AMDF inverts the problem — F0 corresponds to the first strong minimum. AMDF is generally less susceptible to octave errors; autocorrelation can produce spurious peaks at harmonics.

### Fundamental Frequency Estimation (F0)

F0 is estimated only on frames classified as voiced, by converting the peak lag (autocorrelation) or valley lag (AMDF) to frequency:

$$f_0 = \frac{f_s}{\tau_{\max}}$$

where $f_s$ is the sample rate and $\tau_{\max}$ is the lag of the identified peak. Separate frequency search ranges are applied for male (70–300 Hz) and female (150–400 Hz) voices to reduce octave errors.

Experimental results on male and female voice recordings:

| | Autocorrelation | AMDF |
|---|---|---|
| Male voice | 147 Hz | 144 Hz |
| Female voice | 245 Hz | 239 Hz |

The two methods agree to within ~2%, consistent with expected physiological ranges.

### Silence Detection

A frame is classified as silence if both its volume and ZCR fall below configurable thresholds:

```
silence  if  volume < vol_threshold  AND  zcr < zcr_threshold
```

Consecutive silent frames are merged into silence regions and converted to timestamps.

### Voiced / Unvoiced Classification

Each non-silent frame is classified as voiced or unvoiced based on ZCR and STE:

- **Unvoiced**: high ZCR (fricatives have rapid sign changes) AND low STE (fricatives have lower energy than vowels)
- **Voiced**: non-silent and not unvoiced

This mirrors the linguistic reality: unvoiced consonants (e.g. "sz", "ś", "ć") exhibit high ZCR and low energy, while voiced vowels (e.g. "e") show the opposite pattern. The algorithm was validated on recordings of the Polish word *sześć* — which contains exactly one voiced sound — correctly isolating the central vowel in both test recordings across different speakers.

### Clip-Level Features

Four features summarize the entire recording and form the basis of speech/music classification:

**Volume Dynamic Range (VDR)** and **Volume Standard Deviation (VSTD)** — normalized measures of loudness variability:

$$VDR = \frac{\max(v) - \min(v)}{\max(v)}, \quad VSTD = \frac{\sigma(v)}{\max(v)}$$

**Low Short-Time Energy Ratio (LSTER)** — the proportion of frames with energy below half the mean energy. Speech has high LSTER (frequent low-energy pauses); music has low LSTER (more uniform energy):

$$LSTER = \frac{1}{2N} \sum_{n=0}^{N-1} \left[\text{sgn}(0.5 \cdot \overline{STE} - STE(n)) + 1\right]$$

Implemented with a 1-second windowed approach: LSTER is computed per window and averaged, making it robust to global loudness variation.

**High Zero-Crossing Rate Ratio (HZCRR)** — the proportion of frames with ZCR more than 1.5× the local mean. High in speech (fricatives), low in music (tonal consistency).

**ZCR Standard Deviation (ZSTD)** — variability of ZCR over time. High in speech, low in music.

### Speech / Music Classification

The four clip-level features are combined into a weighted score using empirically determined thresholds:

| Feature | Weight | Speech threshold | Music threshold |
|---|---|---|---|
| LSTER | 0.35 | ≥ 0.25 | ≤ 0.15 |
| ZSTD | 0.30 | ≥ 0.025 | ≤ 0.015 |
| HZCRR | 0.20 | ≥ 0.10 | ≤ 0.05 |
| VDR | 0.15 | ≥ 0.70 | ≤ 0.50 |

Each feature is linearly interpolated between its music and speech thresholds to produce a per-feature score in [0, 1]. The weighted sum yields a combined score: values ≥ 0.7 → Speech, ≤ 0.3 → Music, in between → Mixed. A confidence value is derived from the distance to the 0.5 decision boundary.

## Tech Stack

- **NumPy** — vectorized signal processing
- **SciPy** — WAV file loading, peak detection
- **Matplotlib** — static visualizations
- **Pandas** — tabular statistics and export
- **Streamlit** — web interface

## Running the App

```bash
pip install -r requirements.txt
streamlit run app.py
```

Upload a WAV file and explore the analysis tabs: Frame Analysis, Clip Analysis, and Statistics & Export.
