# Audio-Grounded Transcription (`agt`)

[![CI](https://github.com/yuyang199251-bot/audio-grounded-transcription/actions/workflows/ci.yml/badge.svg)](https://github.com/yuyang199251-bot/audio-grounded-transcription/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

Forensic audio-grounded music transcription toolkit and AI Agent Skill for turning real recordings into verified LilyPond sheet music and SMF Type 1 MIDI — without hallucinating unplayed notes or trusting raw single-model output.

[中文文档 (README.zh-CN.md)](README.zh-CN.md)

---

## Why This Exists

Off-the-shelf automatic music transcription (AMT) models often fail on real-world mixes: centered vocals bleed into piano chords, bass overtones masquerade as inner-voice hits, and single-model MIDI exports silently drift or break engraving constraints.

`audio-grounded-transcription` combines **deterministic acoustic forensics**, **multi-model Hungarian reconciliation**, and **hard LilyPond/MIDI/PDF verification gates** into both:

1. A lightweight, dependency-minimal Python library and CLI (`agt`), and
2. A portable **Agent Skill** (`skills/audio-grounded-transcription/`) ready for OpenAI Codex, Antigravity, and other coding agents.

---

## Architecture

```text
Source Audio (stereo mix + optional Demucs stems)
        │
        ├──► Multi-Signal Views: stereo | mix | acc (mix - vocals) | side (L - R) | stem
        │
        ├──► Multi-Model Reconciliation (`agt reconcile`)
        │       • Hungarian onset matching across Kong / Transkun / Basic Pitch
        │       • Consensus draft + timestamped conflict queue
        │       • Playability audit (hand-crossing, >octave spans, overlaps)
        │
        ├──► Acoustic Forensics on Disputed Notes
        │       • `agt partials`    – Piano inharmonicity f_h = h·f0·√(1 + B(h²-1)),
        │                             stereo L/R dB ratio, and L/R phase delta
        │       • `agt attack-corr` – Spectrally whitened harmonic-comb attack
        │                             cross-correlation (orig & side channels)
        │       • `agt slice`       – Normalized / slowed WAV micro-clips for listening
        │
        └──► Single-Source-of-Truth Verification Gates
                • `agt verify-lilypond` – Zero warnings/errors + `Success:` log check
                • `agt verify-midi`     – SMF Type 1, <1.5ms note & CC64 pedal accuracy,
                                          note closure, part-vs-full track parity
                • `agt verify-pdf`      – Vector-only score audit, embedded fonts, margins
```

---

## Installation

```bash
pip install -e .
```

Optional extras:

```bash
# High-quality soxr resampling + PyMuPDF vector PDF auditing + pytest
pip install -e ".[all]"
```

---

## Quickstart CLI Usage

### 1. Measure Piano Inharmonic Partials & Stereo Signature

```bash
agt partials recording.wav --pitch F#4 --times 23.905 44.950 --signal stereo
```

### 2. Cross-Correlate a Disputed Strike Against Confirmed Same-Pitch Hits

```bash
agt attack-corr recording.wav \
  --pitch D4 \
  --query-times 70.700 83.920 \
  --ref-times 2.280 3.155 4.180 \
  --mode side
```

### 3. Export a Slowed Audition Slice for Direct Listening

```bash
agt slice recording.wav --start 69.5 --end 73.0 --speed 0.7 --output review_m24.wav
```

### 4. Reconcile Dual-Model Transcriptions & Audit Playability

```bash
agt reconcile \
  --anchor examples/sample_truth.json \
  --source kong=kong_notes.json \
  --source transkun=transkun_notes.json
```

### 5. Verify Compiled LilyPond Logs, MIDI Timing, and Vector PDF

```bash
agt verify-lilypond build.log
agt verify-midi piano.mid --truth examples/sample_truth.json --ppq 1920 --parity-midi full_score.mid
agt verify-pdf score.pdf --min-margin 13 --min-h-margin 28
```

---

## Using the Agent Skill (Codex / Coding Agents)

Copy `skills/audio-grounded-transcription/` into your agent's skills directory (for example `.agents/skills/audio-grounded-transcription/`):

```text
skills/audio-grounded-transcription/
├── SKILL.md
└── references/
    └── forensic_transcription_playbook.md
```

The skill guides agents through the 5-stage workflow: global calibration -> multi-signal cross-transcription -> acoustic dispute resolution (with `\parenthesize` for inconclusive strikes) -> single-source LilyPond/MIDI generation -> automated QA assertions.

---

## Development & Tests

```bash
pip install -e ".[dev]"
pytest -v
```

---

## License

MIT License — see [LICENSE](LICENSE).
