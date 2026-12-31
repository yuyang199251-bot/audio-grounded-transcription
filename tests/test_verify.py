import json
from pathlib import Path
import mido

from audio_grounded_transcription.verify import (
    verify_lilypond_log,
    verify_midi_against_truth,
    verify_midi_track_parity,
)


def _write_midi_from_truth(truth: dict, path: Path, *, include_extra_vocal_track: bool = False) -> None:
    ppq = int(truth["ppq"])
    bpm = float(truth["bpm"])
    tempo = mido.bpm2tempo(bpm)

    def sec_to_tick(sec: float) -> int:
        return int(round(mido.second2tick(sec, ppq, tempo)))

    mf = mido.MidiFile(type=1, ticks_per_beat=ppq)
    meta = mido.MidiTrack()
    meta.append(mido.MetaMessage("track_name", name="Full" if include_extra_vocal_track else "Piano", time=0))
    meta.append(mido.MetaMessage("set_tempo", tempo=tempo, time=0))
    meta.append(mido.MetaMessage("time_signature", numerator=4, denominator=4, time=0))

    max_sec = max(
        [n["off"] for n in truth["notes"]] + [p[1] for p in truth.get("pedal", [])]
    )
    end_tick = sec_to_tick(max_sec)
    meta.append(mido.MetaMessage("end_of_track", time=end_tick))
    mf.tracks.append(meta)

    track_ids = [0, 1] + ([2] if include_extra_vocal_track else [])
    for ch in track_ids:
        tr = mido.MidiTrack()
        events: list[tuple[int, int, mido.Message]] = []
        for n in truth["notes"]:
            if int(n["track"]) != ch:
                continue
            events.append((sec_to_tick(n["on"]), 1, mido.Message("note_on", channel=ch, note=n["pitch"], velocity=n["vel"])))
            events.append((sec_to_tick(n["off"]), 0, mido.Message("note_off", channel=ch, note=n["pitch"], velocity=0)))
        if ch in (0, 1):
            for down, up in truth.get("pedal", []):
                events.append((sec_to_tick(down), 0, mido.Message("control_change", channel=ch, control=64, value=127)))
                events.append((sec_to_tick(up), 0, mido.Message("control_change", channel=ch, control=64, value=0)))
        events.sort(key=lambda item: (item[0], item[1]))
        prev = 0
        for tick, _, msg in events:
            msg.time = tick - prev
            tr.append(msg)
            prev = tick
        tr.append(mido.MetaMessage("end_of_track", time=end_tick - prev))
        mf.tracks.append(tr)

    mf.save(str(path))


def test_verify_lilypond_log(tmp_path: Path):
    good = tmp_path / "good.log"
    good.write_text("GNU LilyPond 2.26.0\nLayout output to `score.pdf'...\nSuccess: compilation successfully completed\n")
    rep = verify_lilypond_log(good)
    assert rep.passed and rep.has_success and rep.warning_count == 0 and rep.error_count == 0

    bad = tmp_path / "bad.log"
    bad.write_text("score.ly:12:4: warning: barcheck failed\nSuccess: compilation successfully completed\n")
    rep_bad = verify_lilypond_log(bad)
    assert not rep_bad.passed and rep_bad.warning_count == 1


def test_verify_midi_and_track_parity(tmp_path: Path):
    sample_path = Path(__file__).resolve().parent.parent / "examples" / "sample_truth.json"
    truth = json.loads(sample_path.read_text(encoding="utf-8"))

    piano_mid = tmp_path / "piano.mid"
    full_mid = tmp_path / "full.mid"
    _write_midi_from_truth(truth, piano_mid, include_extra_vocal_track=False)
    _write_midi_from_truth(truth, full_mid, include_extra_vocal_track=True)

    rep = verify_midi_against_truth(piano_mid, truth, expected_ppq=1920, max_time_error_ms=1.5)
    assert rep.passed, rep.errors
    assert rep.note_count == len(truth["notes"])
    assert rep.pedal_cycles == len(truth["pedal"])
    assert rep.max_note_error_ms < 1.5
    assert rep.max_pedal_error_ms < 1.5

    ok, parity_errors = verify_midi_track_parity(piano_mid, full_mid, shared_track_indices=(1, 2))
    assert ok, parity_errors
