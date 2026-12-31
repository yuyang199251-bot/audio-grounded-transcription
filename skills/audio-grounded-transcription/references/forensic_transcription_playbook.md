# Forensic Audio-Grounded Transcription Playbook

Technical reference for the `audio-grounded-transcription` workflow and `agt` CLI toolkit.

---

## 1. Multi-Signal Input Construction

Even strong neural transcribers suffer from centered vocal bleed, string accompaniment, or sustain-pedal resonance. Construct four complementary signal views from the source recording:

1. **`stereo` / `mix`**: Preserves unmodified attack transients with zero separation artifacts.
2. **`acc` (`mix - vocals_stem`)**: Subtracts an estimated vocal stem (e.g., Demucs 4-stem `vocals`) while preserving high-frequency instrument transients that 6-stem isolation often attenuates.
3. **`instrument` (e.g., Demucs 6-stem `piano`)**: Suppresses strings, guitars, and non-target ensemble instruments.
4. **`side` (`(L - R) / 2`)**: Exploits the fact that lead vocals are typically center-panned (Mid), cancelling centered voice energy and exposing stereo-miked piano attacks.

### Cross-Model Reconciliation

- Run at least two distinct architectures (e.g., ByteDance Kong CRNN + Transkun 2.0) across multiple signal views.
- Match each prediction stream against the draft anchor per pitch using Hungarian optimal assignment (`agt reconcile`).
- High-consensus notes form the verified baseline; single-source notes, weak-support anchor notes, and high-confidence unmatched candidates are routed to the forensic dispute queue.

---

## 2. Acoustic Forensics for Disputed Notes

When deciding whether a spectral peak at timestamp $t$ is an **independent new key strike** or merely **vocal bleed / lower-note overtone / lingering pedal decay**, apply four complementary tests:

### 2.1 Inharmonicity-Aware Partial Analysis (`agt partials`)

Real piano strings exhibit stiffness inharmonicity:

$$f_h = h f_0 \sqrt{1 + B(h^2 - 1)}$$

where $B \approx 2.2 \times 10^{-4}$ for $f_0 > 250\text{ Hz}$ and $B \approx 1.28 \times 10^{-4}$ for lower strings.

- Inspect harmonics $h = 1 \dots 5$ across `stereo` and `side` signals.
- Genuine new key strikes exhibit coordinated energy across multiple partials with consistent stereo L/R amplitude ratio (dB) and inter-channel phase delta matching clean strikes of the same key elsewhere in the recording.
- Isolated single-partial spikes coinciding with the 2nd or 3rd harmonic of a bass note (or decaying sustain from a previous beat) indicate an overtone ghost rather than a fresh strike.

### 2.2 Spectrally Whitened Harmonic-Comb Attack Cross-Correlation (`agt attack-corr`)

To confirm whether a masked high-frequency strike matches the mechanical attack signature of the same piano key:

1. Extract ~224 ms windows around disputed query times and known clean reference strikes of the same pitch (with ~58 ms pre-roll and Hann edge tapering).
2. Compute FFT in either `orig` (stereo) or `side` (`L - R`) mode.
3. Apply smooth Gaussian-background spectral whitening ($\text{whitening} \approx 0.86$) to suppress tonal sustain and emphasize transient structure.
4. Multiply by an inharmonic Gaussian comb mask centered on $f_h$ within a high-frequency band (e.g., `620–10600 Hz`, `1350–9500 Hz` on `side`, or `3000–10200 Hz`).
5. Cross-correlate against confirmed reference strikes (excluding self-matches within ±170 ms) and inspect top correlation scores and sample lags.

### 2.3 Micro-Slice Auditioning (`agt slice`)

- Export 2–6 second normalized WAV clips around disputed measures at `1.0x` and `0.6x–0.75x` playback speed.
- Compare `mix`, `acc`, and synthesized MIDI render side by side.
- If independent strike evidence remains inconclusive, mark the note `review: true`, engrave it with `\parenthesize` in LilyPond, and document measure, beat, hand, candidate pitch, and exact audio timestamp in PDF bookmarks.

---

## 3. Single-Source-of-Truth Verification Gates

Before shipping any transcription deliverable, pass every automated assertion:

1. **Zero-Warning LilyPond Compilation (`agt verify-lilypond`)**:
   - Compilation log contains `Success:` and zero `warning:` / `error:` lines.
2. **Exact MIDI Timing & Track Parity (`agt verify-midi`)**:
   - SMF Type 1 with uniform track tick lengths and high PPQ (e.g., `1920`).
   - All `note_on` / `note_off` events cleanly paired with zero hanging or overlapping same-channel notes.
   - Maximum timing rounding error relative to canonical truth JSON `< 1.5 ms` for every note onset, offset, and CC64 sustain pedal transition.
   - Shared instrument tracks and Track 0 tempo/key/time-signature meta events are byte-identical between part MIDI and full-score MIDI (`--parity-midi`).
3. **Playability Audit (`agt reconcile`)**:
   - Flag unintended hand crossings, single-hand spans exceeding an octave (`> 12` semitones), and same-pitch overlaps.
4. **Vector PDF Engraving Audit (`agt verify-pdf`)**:
   - Standard page geometry (e.g., A4), zero embedded raster bitmaps (pure vector music engraving), properly embedded font subsets, and verified physical print margins (`> 13 pt` all sides, `> 28 pt` horizontal).
   - Render every page to high-DPI PNG and inspect visually for collisions, spacing, and page turns.
