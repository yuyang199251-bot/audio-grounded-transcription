"""Pitch, MIDI, frequency, and piano string inharmonicity utilities."""

from __future__ import annotations

import math
import re

_SHARP_NAMES = ("C", "C#", "D", "Eb", "E", "F", "F#", "G", "G#", "A", "Bb", "B")
_FLAT_NAMES = ("C", "Db", "D", "Eb", "E", "F", "Gb", "G", "Ab", "A", "Bb", "B")
_LETTER_SEMITONES = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
_PITCH_RE = re.compile(r"^([A-Ga-g])([#b]*)(-?\d+)$")


def midi_to_name(midi_note: float, *, flats: bool = False) -> str:
    """Convert a MIDI pitch number to scientific pitch notation (e.g., 69 -> 'A4')."""
    m = int(round(midi_note))
    names = _FLAT_NAMES if flats else _SHARP_NAMES
    return f"{names[m % 12]}{m // 12 - 1}"


def name_to_midi(name: str) -> int:
    """Parse scientific pitch notation (e.g., 'F#4', 'Bb3', 'C5') into a MIDI integer."""
    match = _PITCH_RE.match(name.strip())
    if not match:
        raise ValueError(f"Invalid pitch name: {name!r}")
    letter, accidentals, octave_str = match.groups()
    semitone = _LETTER_SEMITONES[letter.upper()]
    offset = accidentals.count("#") - accidentals.count("b")
    octave = int(octave_str)
    return (octave + 1) * 12 + semitone + offset


def midi_to_hz(midi_note: float, *, a4_hz: float = 440.0) -> float:
    """Convert MIDI pitch number to fundamental frequency in Hz."""
    return float(a4_hz * (2.0 ** ((float(midi_note) - 69.0) / 12.0)))


def hz_to_midi(freq_hz: float, *, a4_hz: float = 440.0) -> float:
    """Convert frequency in Hz to fractional MIDI pitch number."""
    if freq_hz <= 0:
        raise ValueError(f"Frequency must be positive, got {freq_hz}")
    return float(69.0 + 12.0 * math.log2(float(freq_hz) / a4_hz))


def default_piano_inharmonicity(f0_hz: float) -> float:
    """Return a typical piano string stiffness inharmonicity coefficient B."""
    return 0.00022 if f0_hz > 250.0 else 0.000128


def inharmonic_partial_hz(
    f0_hz: float,
    harmonic: int,
    *,
    inharmonicity_b: float | None = None,
) -> float:
    """Compute the h-th piano partial frequency: f_h = h * f0 * sqrt(1 + B * (h^2 - 1))."""
    if harmonic < 1:
        raise ValueError(f"Harmonic index must be >= 1, got {harmonic}")
    b = default_piano_inharmonicity(f0_hz) if inharmonicity_b is None else inharmonicity_b
    return float(harmonic * f0_hz * math.sqrt(1.0 + b * (harmonic * harmonic - 1.0)))
