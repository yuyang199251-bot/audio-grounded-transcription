"""Audio loading, resampling, and multi-signal variant construction."""

from __future__ import annotations

from dataclasses import dataclass
from math import gcd
from pathlib import Path
from typing import Dict

import numpy as np
import soundfile as sf
from scipy import signal as sp_signal

try:
    import soxr as _soxr
except ImportError:  # pragma: no cover
    _soxr = None


@dataclass(frozen=True)
class AudioTrack:
    """Normalized float32 audio container always shaped as (num_samples, num_channels)."""

    samples: np.ndarray
    sample_rate: int

    @property
    def channels(self) -> int:
        return int(self.samples.shape[1])

    @property
    def duration(self) -> float:
        return float(len(self.samples) / self.sample_rate)


def ensure_2d_float32(samples: np.ndarray) -> np.ndarray:
    """Convert 1D or 2D audio arrays to contiguous float32 shaped (N, C)."""
    arr = np.asarray(samples, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr[:, None]
    elif arr.ndim != 2:
        raise ValueError(f"Expected 1D or 2D audio array, got shape {arr.shape}")
    return np.ascontiguousarray(arr)


def resample_audio(samples: np.ndarray, src_sr: int, dst_sr: int) -> np.ndarray:
    """Resample (N, C) float32 audio using soxr if available, else polyphase scipy."""
    arr = ensure_2d_float32(samples)
    if src_sr == dst_sr:
        return arr
    if _soxr is not None:
        out = _soxr.resample(arr, src_sr, dst_sr)
        return ensure_2d_float32(out)
    factor = gcd(int(src_sr), int(dst_sr))
    up = int(dst_sr) // factor
    down = int(src_sr) // factor
    out = sp_signal.resample_poly(arr, up, down, axis=0)
    return ensure_2d_float32(out)


def load_audio(path: str | Path, *, target_sr: int | None = None) -> AudioTrack:
    """Load an audio file via soundfile and optionally resample to target_sr."""
    data, sr = sf.read(str(path), dtype="float32", always_2d=True)
    if target_sr is not None and sr != target_sr:
        data = resample_audio(data, sr, target_sr)
        sr = target_sr
    return AudioTrack(samples=ensure_2d_float32(data), sample_rate=int(sr))


def build_signal_variants(
    mix: AudioTrack,
    *,
    vocals_stem: AudioTrack | None = None,
    instrument_stem: AudioTrack | None = None,
) -> Dict[str, AudioTrack]:
    """Build multi-signal forensic tracks: stereo, mix (mono), side (L-R), acc, and stem.

    - ``stereo``: original stereo signal (or mono duplicated only if needed by callers)
    - ``mix``: mono fold-down ``(L + R) / 2``
    - ``side``: center-cancelled difference ``(L - R) / 2`` for rejecting centered vocals
    - ``left`` / ``right``: isolated channels when stereo
    - ``acc``: vocal-subtracted mix (``mix - vocals_stem``) preserving high-frequency attacks
    - ``instrument``: optional isolated stem (e.g. Demucs 6-stem piano track)
    """
    sr = mix.sample_rate
    x = mix.samples
    variants: Dict[str, AudioTrack] = {
        "stereo": mix,
        "mix": AudioTrack(samples=x.mean(axis=1, keepdims=True).astype(np.float32), sample_rate=sr),
    }

    if mix.channels >= 2:
        left = x[:, 0:1]
        right = x[:, 1:2]
        side = 0.5 * (left - right)
        variants["left"] = AudioTrack(samples=np.ascontiguousarray(left), sample_rate=sr)
        variants["right"] = AudioTrack(samples=np.ascontiguousarray(right), sample_rate=sr)
        variants["side"] = AudioTrack(samples=np.ascontiguousarray(side), sample_rate=sr)

    if vocals_stem is not None:
        v = vocals_stem.samples
        if vocals_stem.sample_rate != sr:
            v = resample_audio(v, vocals_stem.sample_rate, sr)
        min_len = min(len(x), len(v))
        if v.shape[1] == 1 and x.shape[1] > 1:
            v = np.repeat(v, x.shape[1], axis=1)
        elif x.shape[1] == 1 and v.shape[1] > 1:
            v = v.mean(axis=1, keepdims=True)
        acc = x[:min_len] - v[:min_len]
        variants["acc"] = AudioTrack(samples=np.ascontiguousarray(acc.astype(np.float32)), sample_rate=sr)

    if instrument_stem is not None:
        inst = instrument_stem.samples
        if instrument_stem.sample_rate != sr:
            inst = resample_audio(inst, instrument_stem.sample_rate, sr)
        variants["instrument"] = AudioTrack(samples=inst, sample_rate=sr)

    return variants
