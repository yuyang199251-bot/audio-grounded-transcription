import math
import pytest

from audio_grounded_transcription.pitch import (
    hz_to_midi,
    inharmonic_partial_hz,
    midi_to_hz,
    midi_to_name,
    name_to_midi,
)


def test_pitch_name_roundtrip():
    assert name_to_midi("A4") == 69
    assert name_to_midi("C4") == 60
    assert name_to_midi("F#4") == 66
    assert name_to_midi("Bb3") == 58
    assert midi_to_name(69) == "A4"
    assert midi_to_name(66) == "F#4"
    assert midi_to_name(66, flats=True) == "Gb4"


def test_hz_midi_conversion():
    assert math.isclose(midi_to_hz(69), 440.0, rel_tol=1e-9)
    assert math.isclose(hz_to_midi(440.0), 69.0, rel_tol=1e-9)
    assert math.isclose(hz_to_midi(midi_to_hz(60)), 60.0, rel_tol=1e-9)


def test_inharmonic_partials_stretch_upward():
    f0 = midi_to_hz(69)
    p1 = inharmonic_partial_hz(f0, 1)
    p5 = inharmonic_partial_hz(f0, 5)
    assert math.isclose(p1, f0, rel_tol=1e-12)
    assert p5 > 5.0 * f0


def test_invalid_inputs():
    with pytest.raises(ValueError):
        name_to_midi("H4")
    with pytest.raises(ValueError):
        hz_to_midi(0.0)
    with pytest.raises(ValueError):
        inharmonic_partial_hz(440.0, 0)
