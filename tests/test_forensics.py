from pathlib import Path
import numpy as np
import soundfile as sf

from audio_grounded_transcription.forensics import (
    analyze_partials,
    correlate_attack_against_references,
    detect_onset_novelty,
    export_audition_slice,
    spectral_peaks,
)
from audio_grounded_transcription.pitch import inharmonic_partial_hz, midi_to_hz, name_to_midi
from audio_grounded_transcription.signals import AudioTrack, build_signal_variants


def _synthesize_piano_strike(
    sr: int,
    duration: float,
    midi_note: int,
    pan_lr: tuple[float, float] = (0.9, 0.35),
    phase_shift_rad: float = 0.4,
    num_harmonics: int = 8,
) -> np.ndarray:
    n = int(round(sr * duration))
    t = np.arange(n, dtype=np.float64) / sr
    env = np.exp(-t * 5.0) * (1.0 - np.exp(-t * 160.0))
    f0 = midi_to_hz(midi_note)
    left = np.zeros(n, dtype=np.float64)
    right = np.zeros(n, dtype=np.float64)
    for h in range(1, num_harmonics + 1):
        fh = inharmonic_partial_hz(f0, h)
        if fh >= 0.45 * sr:
            break
        amp = 0.5 / (h**1.15)
        left += amp * pan_lr[0] * np.sin(2.0 * np.pi * fh * t)
        right += amp * pan_lr[1] * np.sin(2.0 * np.pi * fh * t + phase_shift_rad)
    return np.stack([left * env, right * env], axis=1).astype(np.float32)


def test_signal_variants_cancel_centered_vocal():
    sr = 12000
    t = np.arange(sr, dtype=np.float64) / sr
    centered_vocal = 0.4 * np.sin(2.0 * np.pi * 523.25 * t)
    stereo = np.stack([centered_vocal, centered_vocal], axis=1).astype(np.float32)
    piano = _synthesize_piano_strike(sr, 1.0, name_to_midi("D4"), pan_lr=(0.8, 0.2))

    mix = AudioTrack(samples=stereo + piano, sample_rate=sr)
    variants = build_signal_variants(mix)

    # Side channel cancels the centered vocal completely while retaining panned piano.
    side_energy = float(np.sqrt(np.mean(variants["side"].samples**2)))
    assert side_energy > 0.01

    vocal_only = AudioTrack(samples=stereo, sample_rate=sr)
    vocal_side = build_signal_variants(vocal_only)["side"].samples
    assert float(np.max(np.abs(vocal_side))) < 1e-6


def test_analyze_partials_detects_inharmonic_stereo_signature():
    sr = 12000
    buf = np.zeros((sr * 2, 2), dtype=np.float32)
    strike = _synthesize_piano_strike(sr, 0.8, name_to_midi("F#4"), pan_lr=(0.9, 0.3), phase_shift_rad=0.5)
    buf[int(0.5 * sr) : int(0.5 * sr) + len(strike)] += strike
    track = AudioTrack(samples=buf, sample_rate=sr)

    res = analyze_partials(track, "F#4", [0.5, 1.4], low_harmonic=1, high_harmonic=4)
    hit_readings = res[0.5]
    quiet_readings = res[1.4]

    assert all(r.peak_hz is not None for r in hit_readings)
    assert hit_readings[0].lr_db is not None and hit_readings[0].lr_db > 6.0
    assert all(r.peak_hz is None for r in quiet_readings)


def test_attack_cross_correlation_separates_true_hit_from_wrong_pitch():
    sr = 24000
    buf = np.zeros((sr * 4, 2), dtype=np.float32)
    d4 = _synthesize_piano_strike(sr, 0.5, name_to_midi("D4"), pan_lr=(0.85, 0.3), num_harmonics=16)
    g4 = _synthesize_piano_strike(sr, 0.5, name_to_midi("G4"), pan_lr=(0.3, 0.85), num_harmonics=16)

    # Place two reference D4 hits at 0.5s and 1.5s, a query D4 hit at 2.5s, and a non-D4 hit at 3.2s
    for onset in (0.5, 1.5, 2.5):
        i0 = int(onset * sr)
        buf[i0 : i0 + len(d4)] += d4
    i_wrong = int(3.2 * sr)
    buf[i_wrong : i_wrong + len(g4)] += g4

    track = AudioTrack(samples=buf, sample_rate=sr)
    matches = correlate_attack_against_references(
        track,
        "D4",
        query_times=[2.5, 3.2],
        reference_times=[0.5, 1.5],
        mode="orig",
        band_hz=(500.0, 9000.0),
    )

    true_score = matches[0].top_scores[0]
    false_score = matches[1].top_scores[0]
    assert true_score > 0.75
    assert true_score > false_score + 0.35


def test_onset_novelty_peaks_and_slice_export(tmp_path: Path):
    sr = 12000
    buf = np.zeros((sr * 2, 2), dtype=np.float32)
    strike = _synthesize_piano_strike(sr, 0.6, name_to_midi("C5"))
    buf[int(0.8 * sr) : int(0.8 * sr) + len(strike)] += strike
    track = AudioTrack(samples=buf, sample_rate=sr)

    times, power = detect_onset_novelty(track)
    assert len(times) > 0
    peak_time = float(times[int(np.argmax(power))])
    assert abs(peak_time - 0.8) < 0.08

    peaks = spectral_peaks(track, 0.82, top_k=5)
    assert len(peaks) >= 1
    assert any(abs(m - 72.0) < 0.3 for m, _ in peaks)

    out_wav = export_audition_slice(track, 0.7, 1.2, tmp_path / "slow.wav", speed_factor=0.5)
    data, out_sr = sf.read(str(out_wav))
    assert out_sr == sr
    assert len(data) > int(0.8 * sr)  # slowed to ~1.0s
