---
name: audio-grounded-transcription
description: >-
  Source-faithful forensic music transcription from audio recordings (and optional reference scores)
  with multi-signal stem separation, dual-model cross-verification, piano partial/phase/attack forensics,
  and single-source-of-truth LilyPond PDF + MIDI verification. Use for transcribing piano, vocals,
  chamber music, and overlapping winds when accuracy matters; not for free arrangement or improvisation.
---

# Audio-Grounded Music Transcription & Publication-Grade Engraving

## Scope

- **Use for**: Recovering source-faithful notes, rhythms, voicing, hand splits, and sustain pedal markings from stereo mixes or multitrack recordings (piano, vocals, overlapping wind parts, chamber ensembles), delivering compiled LilyPond PDF scores and matched SMF Type 1 MIDI files.
- **Do not use for**: Hallucinating unplayed notes from music theory, composing counterlines, or claiming an unverified draft as a composer-original score. Keep adaptations in a separate clearly labeled deliverable.

## Core Principles

1. **Multi-Signal, Multi-Model Cross-Verification (Never Single-Model Raw Output)**:
   - Separate stems first (e.g., Demucs 4-stem and 6-stem) and build at least four complementary audio views: original stereo `mix`, vocal-subtracted `acc`, isolated instrument stem (`piano`), and center-cancelled `side` (`(L - R) / 2`).
   - Run at least two independent transcription models (e.g., ByteDance Kong piano transcription + Transkun 2.0, or Basic Pitch/pYIN for winds/vocals) and reconcile them locally via optimal Hungarian onset matching (`agt reconcile`) to produce a consensus draft plus a timestamped conflict queue.
2. **Acoustic Forensics + Micro-Slice Auditioning**:
   - Whenever models disagree or vocals/overtones mask an inner voice, do **not** guess from harmony. Measure:
     - piano string inharmonic partials ($f_h = h f_0 \sqrt{1 + B(h^2 - 1)}$) via `agt partials`,
     - stereo L/R amplitude ratio (dB) and inter-channel phase difference (degrees),
     - spectrally whitened harmonic-comb attack cross-correlation against confirmed same-pitch strikes (`agt attack-corr`).
   - Export short normalized/slowed WAV slices (`agt slice --speed 0.7`) and listen directly before committing disputed notes.
   - Any note still lacking decisive independent strike evidence **must be parenthesized** (`\parenthesize` in LilyPond) and listed with exact audio timestamps in the review table/PDF bookmarks.
3. **Single Source of Truth, Decoupled Notation vs. Performance Time**:
   - Full score, individual parts, and MIDI outputs must all compile from one canonical truth JSON.
   - Keep **engraved notation** clean and readable (stable meter, barlines, idiomatic hand splits) while **MIDI** carries a high-resolution tempo map preserving rubato and phrasing.
4. **Context Hygiene**:
   - Keep stem separation, neural inference, FFT arrays, and full diagnostic logs inside local scripts and artifacts. Only surface concise conflict summaries, targeted audio clips, and rendered score pages for judgment.
5. **Phrase-First or Phased Execution**:
   - For missing passages or overlapping wind phrases, transcribe the smallest audible phrase first as an explicitly provisional draft and confirm before expanding.
   - For full-piece recordings: run a full consensus draft -> generate local conflict queue -> run deep acoustic forensics only on disputed measures -> compile and run automated verification assertions.

## Standard 5-Stage Pipeline

See [references/forensic_transcription_playbook.md](./references/forensic_transcription_playbook.md) for acoustic formulas, signal construction details, and hard QA thresholds.

1. **Global Calibration**: Establish key(s), meter(s), pickup measure, modulations, and beat/tempo map against the source audio.
2. **Multi-Signal Separation & Cross-Transcription**: Construct `stereo`, `acc`, `instrument`, and `side` views; run dual transcribers and build the conflict queue (`agt reconcile`).
3. **Forensic Dispute Resolution**: Run `agt partials`, `agt attack-corr`, and `agt slice` on disputed timestamps; record confirmed notes and `review: true` parenthesized notes into the canonical truth JSON.
4. **Single-Source Engraving & Playback Loop**: Generate LilyPond scores and SMF Type 1 MIDI files from the canonical JSON; render representative phrases with a SoundFont synthesizer to A/B against the source audio.
5. **Hard Automated Verification & Visual Inspection**: Run `agt verify-lilypond`, `agt verify-midi` (sub-1.5ms note and CC64 pedal tolerance + part-vs-score track parity), and `agt verify-pdf` (vector-only engraving, embedded fonts, safe print margins), then visually inspect every rendered score page before delivery.
