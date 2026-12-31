"""Acoustic forensic algorithms for verifying disputed or masked musical notes."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import soundfile as sf
from scipy import fft as sp_fft
from scipy import ndimage as sp_ndimage
from scipy import signal as sp_signal

from .pitch import (
    default_piano_inharmonicity,
    hz_to_midi,
    inharmonic_partial_hz,
    midi_to_hz,
    name_to_midi,
)
from .signals import AudioTrack, resample_audio


@dataclass(frozen=True)
class PartialReading:
    """Measured acoustic properties of a single harmonic partial at a candidate timestamp."""

    harmonic: int
    expected_hz: float
    peak_hz: float | None
    amplitude: float
    side_amplitude: float
    lr_db: float | None
    lr_phase_deg: float | None


@dataclass(frozen=True)
class AttackCorrelationMatch:
    """Cross-correlation result between a disputed timestamp and confirmed same-pitch strikes."""

    query_time: float
    top_scores: tuple[float, ...]
    reference_times: tuple[float, ...]
    lag_samples: tuple[int, ...]


def analyze_partials(
    track: AudioTrack,
    pitch_spec: int | str,
    timestamps: Sequence[float],
    *,
    low_harmonic: int = 1,
    high_harmonic: int = 5,
    window_sec: float = 0.311,
    fft_size: int = 65536,
    min_amp: float = 0.04,
    side_weight: float = 1.5,
    inharmonicity_b: float | None = None,
) -> dict[float, list[PartialReading]]:
    """Measure harmonics 1..N with piano string inharmonicity, stereo L/R dB, and phase delta.

    For each candidate timestamp, searches an inharmonicity-aware window around each expected
    partial and combines total amplitude with center-rejected side amplitude (`|L - R|/2`) so
    stereo instrument partials stand out against centered vocal energy.
    """
    midi_note = name_to_midi(pitch_spec) if isinstance(pitch_spec, str) else int(pitch_spec)
    f0 = midi_to_hz(midi_note)
    sr = track.sample_rate
    x = track.samples
    freqs = sp_fft.rfftfreq(fft_size, 1.0 / sr)
    win_samples = max(16, int(round(window_sec * sr)))
    hann = np.hanning(win_samples)[:, None]

    results: dict[float, list[PartialReading]] = {}
    for t in timestamps:
        i0 = max(0, int(round(t * sr)))
        seg = x[i0 : i0 + win_samples]
        if len(seg) < win_samples:
            pad = np.zeros((win_samples - len(seg), x.shape[1]), dtype=np.float32)
            seg = np.vstack([seg, pad])

        spec = sp_fft.rfft(seg * hann, n=fft_size, axis=0) * (4000.0 / win_samples)
        if spec.shape[1] >= 2:
            side_spec = 0.5 * (spec[:, 0] - spec[:, 1])
            side_amp = np.abs(side_spec)
            amp = np.linalg.norm(spec[:, :2], axis=1) / np.sqrt(2.0)
        else:
            side_amp = np.zeros(len(freqs), dtype=np.float64)
            amp = np.abs(spec[:, 0])

        score = amp + side_weight * side_amp
        readings: list[PartialReading] = []

        for h in range(low_harmonic, high_harmonic + 1):
            expected = inharmonic_partial_hz(f0, h, inharmonicity_b=inharmonicity_b)
            lo_hz = max(0.0, expected - 7.0 - 0.002 * expected)
            hi_hz = expected + 8.0 + expected * 0.001 * (h * h / 2.0)
            cand = np.where((freqs >= lo_hz) & (freqs <= hi_hz))[0]
            if len(cand) == 0:
                readings.append(PartialReading(h, expected, None, 0.0, 0.0, None, None))
                continue

            sub_score = score[cand]
            peaks, _ = sp_signal.find_peaks(sub_score)
            best_idx = int(cand[peaks][np.argmax(sub_score[peaks])]) if len(peaks) else int(cand[np.argmax(sub_score)])

            if float(amp[best_idx]) < min_amp:
                readings.append(PartialReading(h, expected, None, float(amp[best_idx]), float(side_amp[best_idx]), None, None))
                continue

            lr_db: float | None = None
            lr_phase: float | None = None
            if spec.shape[1] >= 2:
                left_c = spec[best_idx, 0]
                right_c = spec[best_idx, 1]
                ratio = left_c / (right_c + 1e-12)
                lr_db = float(20.0 * np.log10((abs(left_c) + 1e-12) / (abs(right_c) + 1e-12)))
                lr_phase = float(np.angle(ratio, deg=True))

            readings.append(
                PartialReading(
                    harmonic=h,
                    expected_hz=expected,
                    peak_hz=float(freqs[best_idx]),
                    amplitude=float(amp[best_idx]),
                    side_amplitude=float(side_amp[best_idx]),
                    lr_db=lr_db,
                    lr_phase_deg=lr_phase,
                )
            )
        results[float(t)] = readings
    return results


def spectral_peaks(
    track: AudioTrack,
    t: float,
    *,
    window_sec: float = 0.24,
    fft_size: int = 32768,
    top_k: int = 15,
    min_hz: float = 34.0,
    max_hz: float = 3000.0,
    subtract_prev_sec: float = 0.0,
    min_scaled_amp: float = 0.1,
) -> list[tuple[float, float]]:
    """Return top spectral peaks as ``(fractional_midi, scaled_amplitude)`` pairs."""
    sr = track.sample_rate
    x = track.samples

    def _mag(start_t: float) -> np.ndarray:
        i0 = max(0, int(round(start_t * sr)))
        n = max(16, int(round(window_sec * sr)))
        seg = x[i0 : i0 + n]
        if len(seg) < n:
            seg = np.vstack([seg, np.zeros((n - len(seg), x.shape[1]), dtype=np.float32)])
        z = sp_fft.rfft(seg * np.hanning(n)[:, None], n=fft_size, axis=0)
        return np.linalg.norm(z, axis=1) * 4.0 / n / np.sqrt(z.shape[-1])

    spec = _mag(t)
    if subtract_prev_sec > 0.0:
        spec = np.maximum(spec - _mag(max(0.0, t - subtract_prev_sec)), 0.0)

    peaks, _ = sp_signal.find_peaks(spec)
    lo_bin = int(min_hz * fft_size / sr)
    hi_bin = int(max_hz * fft_size / sr)
    peaks = peaks[(peaks > lo_bin) & (peaks < hi_bin)]
    top = peaks[spec[peaks].argsort()[::-1][:top_k]]

    out: list[tuple[float, float]] = []
    for idx in top:
        scaled = float(spec[idx] * 1000.0)
        if scaled > min_scaled_amp:
            freq = float(idx * sr / fft_size)
            out.append((hz_to_midi(freq), round(scaled, 2)))
    return out


def detect_onset_novelty(
    track: AudioTrack,
    *,
    f_low_hz: float = 50.0,
    f_high_hz: float = 4700.0,
    window_sec: float = 0.09,
    hop_samples: int = 60,
    lag_sec: float = 0.04,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute multiband log-compressed spectral flux onset novelty curve."""
    sr = track.sample_rate
    x = track.samples
    n = max(16, int(round(window_sec * sr / 2.0)) * 2)
    hann = np.hanning(n).astype(np.float32)
    padded = np.pad(x, ((n // 2, n // 2), (0, 0)))
    frames = np.lib.stride_tricks.sliding_window_view(padded, n, axis=0)[::hop_samples]

    b0 = max(1, int(round(n * f_low_hz / sr)))
    b1 = min(n // 2 + 1, int(round(n * f_high_hz / sr)))

    mags = []
    for start in range(0, len(frames), 1000):
        chunk = frames[start : start + 1000]
        spec = np.fft.rfft(chunk * hann[None, None, :], axis=-1)[:, :, b0:b1]
        mags.append(np.linalg.norm(spec, axis=1))
    s = np.log1p(np.concatenate(mags, axis=0) * 3.0)

    lag_frames = max(1, int(round(lag_sec * sr / hop_samples)))
    if len(s) <= lag_frames:
        return np.array([], dtype=np.float64), np.array([], dtype=np.float64)

    diff = np.maximum(s[lag_frames:] - s[:-lag_frames], 0.0)
    power = sp_ndimage.gaussian_filter1d(np.sum(diff**1.3, axis=-1) ** (1.0 / 1.3), 1.0)
    times = (np.arange(len(diff)) + lag_frames / 2.0) * hop_samples / sr
    return times, power


def correlate_attack_against_references(
    track: AudioTrack,
    pitch_spec: int | str,
    query_times: Sequence[float],
    reference_times: Sequence[float],
    *,
    mode: str = "orig",
    whitening: float = 0.86,
    band_hz: tuple[float, float] = (620.0, 10600.0),
    window_sec: float = 0.224,
    pre_roll_sec: float = 0.058,
    max_lag_sec: float = 0.058,
    exclude_self_sec: float = 0.17,
    top_k: int = 5,
    fft_size: int = 8192,
    inharmonicity_b: float | None = None,
) -> list[AttackCorrelationMatch]:
    """Validate disputed key strikes via spectrally whitened harmonic-comb cross-correlation.

    Compares each disputed timestamp against confirmed same-pitch strikes from the same
    recording. Supports ``mode='orig'`` (full stereo/mono) and ``mode='side'`` (L-R center
    rejection to isolate stereo piano transients under centered vocals).
    """
    if mode not in ("orig", "side"):
        raise ValueError(f"mode must be 'orig' or 'side', got {mode!r}")
    if not query_times or not reference_times:
        return []

    midi_note = name_to_midi(pitch_spec) if isinstance(pitch_spec, str) else int(pitch_spec)
    f0 = midi_to_hz(midi_note)
    sr = track.sample_rate
    x = track.samples
    if mode == "side" and x.shape[1] < 2:
        raise ValueError("mode='side' requires stereo audio (>= 2 channels)")

    q_times = [float(t) for t in query_times]
    r_times = [float(t) for t in reference_times]
    all_times = np.array(q_times + r_times, dtype=np.float64)

    n_win = max(64, int(round(window_sec * sr)))
    n_fft = max(fft_size, 1 << (n_win - 1).bit_length())
    pad_edge = n_win + int(round(pre_roll_sec * sr)) + 16
    x_pad = np.pad(x, ((pad_edge, pad_edge), (0, 0)))

    starts = np.rint((all_times - pre_roll_sec) * sr).astype(int) + pad_edge
    indices = starts[:, None] + np.arange(n_win)[None, :]
    windows = x_pad[indices].astype(np.float64)

    taper_len = min(n_win // 2, max(8, int(round(0.038 * sr))))
    taper = np.hanning(taper_len * 2)
    windows[:, :taper_len] *= taper[None, :taper_len, None]
    windows[:, -taper_len:] *= taper[None, taper_len:, None]

    spec = sp_fft.rfft(windows, n=n_fft, axis=1)
    if mode == "side":
        spec = (spec[:, :, 0:1] - spec[:, :, 1:2])

    freqs = sp_fft.rfftfreq(n_fft, 1.0 / sr)
    mag = np.linalg.norm(spec, axis=2)
    smooth_bg = sp_ndimage.gaussian_filter1d(mag, 9.7, axis=1)
    eps = np.maximum(0.001, 0.02 * (np.maximum(freqs, 1800.0) / 3000.0) ** -1.38)
    band_ref = (freqs > 900.0) & (freqs < min(5000.0, 0.48 * sr))
    amp_scale = np.mean(smooth_bg[:, band_ref], axis=1) if np.any(band_ref) else np.mean(smooth_bg, axis=1)
    denom = (eps[None, :] + smooth_bg + 0.095 * amp_scale[:, None])[:, :, None]
    spec = spec / (np.maximum(denom, 1e-12) ** whitening)

    max_h = max(1, int(min(band_hz[1], 0.49 * sr) / f0))
    harmonics = np.arange(1, max_h + 1, dtype=np.float64)[None, :]
    b = default_piano_inharmonicity(f0) if inharmonicity_b is None else inharmonicity_b
    partial_freqs = (harmonics * f0) * np.sqrt(1.0 + b * (harmonics**2 - 1.0))
    widths = 18.0 + 0.005 * partial_freqs
    comb = 0.82 * np.exp(-0.5 * ((freqs[:, None] - partial_freqs) / widths) ** 2).max(axis=1) + 0.18
    comb[(freqs < band_hz[0]) | (freqs > band_hz[1])] = 0.0
    spec *= np.sqrt(comb[None, :, None])

    energies = np.linalg.norm(spec, axis=(1, 2))
    hlag = min(n_fft // 2 - 1, max(1, int(round(max_lag_sec * sr))))
    lag_idx = np.arange(-hlag, hlag + 1)

    n_q = len(q_times)
    r_arr = np.array(r_times, dtype=np.float64)
    ref_spec = spec[n_q:]
    ref_energy = energies[n_q:]

    matches: list[AttackCorrelationMatch] = []
    for i, qt in enumerate(q_times):
        cross = (spec[i : i + 1] * ref_spec.conj()).sum(axis=2)
        corr_time = sp_fft.irfft(cross, n=n_fft, axis=1)[:, lag_idx] * (n_fft / 2.0)
        corr = corr_time / (energies[i] * ref_energy[:, None] + 1e-9)
        best_lags = lag_idx[corr.argmax(axis=1)]
        best_scores = corr.max(axis=1)
        best_scores[np.abs(r_arr - qt) < exclude_self_sec] = -1.0

        k = min(top_k, len(r_times))
        order = np.argsort(-best_scores)[:k]
        matches.append(
            AttackCorrelationMatch(
                query_time=qt,
                top_scores=tuple(float(best_scores[j]) for j in order),
                reference_times=tuple(float(r_arr[j]) for j in order),
                lag_samples=tuple(int(best_lags[j]) for j in order),
            )
        )
    return matches


def export_audition_slice(
    track: AudioTrack,
    start_sec: float,
    end_sec: float,
    output_path: str | Path,
    *,
    speed_factor: float = 1.0,
    gain: float = 1.0,
    mono: bool = True,
) -> Path:
    """Export a normalized (optionally pitch-proportional slowed) audition WAV clip."""
    if end_sec <= start_sec:
        raise ValueError("end_sec must be greater than start_sec")
    if speed_factor <= 0:
        raise ValueError("speed_factor must be positive")

    sr = track.sample_rate
    i0 = max(0, int(round(start_sec * sr)))
    i1 = min(len(track.samples), int(round(end_sec * sr)))
    if i1 <= i0:
        raise ValueError(f"Requested slice [{start_sec}, {end_sec}] is empty for track duration {track.duration:.3f}s")

    clip = track.samples[i0:i1]
    if mono and clip.shape[1] > 1:
        clip = clip.mean(axis=1, keepdims=True)
    if speed_factor != 1.0:
        target_sr = max(1000, int(round(sr / speed_factor)))
        clip = resample_audio(clip, sr, target_sr)

    peak = float(np.max(np.abs(clip)))
    if peak > 1e-9:
        clip = np.clip(clip * (0.98 * gain / peak), -1.0, 1.0)

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out_path), clip, sr, format="WAV", subtype="PCM_16")
    return out_path
