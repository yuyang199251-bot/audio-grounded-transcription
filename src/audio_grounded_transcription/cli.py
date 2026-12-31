"""Command-line interface (`agt`) for audio-grounded music transcription verification."""

from __future__ import annotations

import argparse
import dataclasses
import json
from pathlib import Path
from typing import Sequence

from .forensics import (
    analyze_partials,
    correlate_attack_against_references,
    export_audition_slice,
)
from .reconcile import NoteEvent, audit_playability, reconcile_sources
from .signals import build_signal_variants, load_audio
from .verify import (
    verify_lilypond_log,
    verify_midi_against_truth,
    verify_midi_track_parity,
    verify_pdf_engraving,
)


def _load_note_events(path: str | Path) -> list[NoteEvent]:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    items = raw["notes"] if isinstance(raw, dict) and "notes" in raw else raw
    events: list[NoteEvent] = []
    for item in items:
        events.append(
            NoteEvent(
                pitch=int(item["pitch"]),
                start=float(item.get("start", item.get("on"))),
                end=float(item.get("end", item.get("off"))),
                velocity=int(item.get("velocity", item.get("vel", 80))),
                track=int(item.get("track", 0)),
                confidence=float(item.get("confidence", item.get("score", 1.0))),
                grace=bool(item.get("grace", False)),
                review=bool(item.get("review", False)),
            )
        )
    return events


def _cmd_partials(args: argparse.Namespace) -> int:
    track = load_audio(args.audio, target_sr=args.sr)
    variants = build_signal_variants(track)
    signal_track = variants[args.signal]
    results = analyze_partials(
        signal_track,
        args.pitch,
        args.times,
        low_harmonic=args.low_harmonic,
        high_harmonic=args.high_harmonic,
        window_sec=args.window,
    )
    payload = {
        str(t): [dataclasses.asdict(r) for r in readings]
        for t, readings in results.items()
    }
    print(json.dumps(payload, indent=2))
    return 0


def _cmd_attack_corr(args: argparse.Namespace) -> int:
    track = load_audio(args.audio, target_sr=args.sr)
    matches = correlate_attack_against_references(
        track,
        args.pitch,
        args.query_times,
        args.ref_times,
        mode=args.mode,
        band_hz=(args.band_low, args.band_high),
    )
    print(json.dumps([dataclasses.asdict(m) for m in matches], indent=2))
    return 0


def _cmd_slice(args: argparse.Namespace) -> int:
    track = load_audio(args.audio, target_sr=args.sr)
    out = export_audition_slice(
        track,
        args.start,
        args.end,
        args.output,
        speed_factor=args.speed,
        gain=args.gain,
        mono=not args.stereo,
    )
    print(json.dumps({"output": str(out), "start": args.start, "end": args.end, "speed": args.speed}))
    return 0


def _cmd_reconcile(args: argparse.Namespace) -> int:
    anchor = _load_note_events(args.anchor)
    sources = {}
    for spec in args.source:
        if "=" not in spec:
            raise ValueError(f"--source must use NAME=PATH format, got {spec!r}")
        name, path = spec.split("=", 1)
        sources[name] = _load_note_events(path)
    support, conflicts = reconcile_sources(
        anchor,
        sources,
        onset_tol_sec=args.tol,
        min_consensus_sources=args.min_support,
    )
    playability = audit_playability(anchor)
    print(
        json.dumps(
            {
                "anchor_count": len(anchor),
                "conflict_count": len(conflicts),
                "playability_issue_count": len(playability),
                "conflicts": [dataclasses.asdict(c) for c in conflicts],
                "playability_issues": [dataclasses.asdict(p) for p in playability],
                "support_summary": [
                    {"pitch_name": row["pitch_name"], "start": row["note"]["start"], "sources": sorted(row["matches"].keys())}
                    for row in support
                ],
            },
            indent=2,
        )
    )
    return 0


def _cmd_verify_midi(args: argparse.Namespace) -> int:
    truth = json.loads(Path(args.truth).read_text(encoding="utf-8"))
    report = verify_midi_against_truth(
        args.midi,
        truth,
        max_time_error_ms=args.max_error_ms,
        expected_ppq=args.ppq,
        track_limit=args.track_limit,
    )
    payload = dataclasses.asdict(report)
    if args.parity_midi:
        ok, parity_errors = verify_midi_track_parity(args.midi, args.parity_midi)
        payload["parity_passed"] = ok
        payload["parity_errors"] = parity_errors
        passed = report.passed and ok
    else:
        passed = report.passed
    print(json.dumps(payload, indent=2))
    return 0 if passed else 1


def _cmd_verify_lilypond(args: argparse.Namespace) -> int:
    report = verify_lilypond_log(args.log)
    print(json.dumps(dataclasses.asdict(report), indent=2))
    return 0 if report.passed else 1


def _cmd_verify_pdf(args: argparse.Namespace) -> int:
    report = verify_pdf_engraving(
        args.pdf,
        min_margin_pt=args.min_margin,
        min_horizontal_margin_pt=args.min_h_margin,
        require_vector_only=not args.allow_raster,
    )
    print(json.dumps(dataclasses.asdict(report), indent=2))
    return 0 if report.passed else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="agt",
        description="Forensic audio-grounded music transcription and score verification CLI.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_part = sub.add_parser("partials", help="Measure piano inharmonic partials, L/R dB, and phase delta.")
    p_part.add_argument("audio", help="Path to source audio file.")
    p_part.add_argument("--pitch", required=True, help="Target pitch (e.g. F#4 or MIDI number).")
    p_part.add_argument("--times", type=float, nargs="+", required=True, help="Candidate timestamps in seconds.")
    p_part.add_argument("--signal", default="stereo", choices=["stereo", "mix", "side", "left", "right"])
    p_part.add_argument("--sr", type=int, default=12000)
    p_part.add_argument("--low-harmonic", type=int, default=1)
    p_part.add_argument("--high-harmonic", type=int, default=5)
    p_part.add_argument("--window", type=float, default=0.311)
    p_part.set_defaults(func=_cmd_partials)

    p_corr = sub.add_parser("attack-corr", help="Whitened harmonic-comb attack cross-correlation.")
    p_corr.add_argument("audio", help="Path to stereo source audio file.")
    p_corr.add_argument("--pitch", required=True, help="Target pitch (e.g. D4).")
    p_corr.add_argument("--query-times", type=float, nargs="+", required=True)
    p_corr.add_argument("--ref-times", type=float, nargs="+", required=True)
    p_corr.add_argument("--mode", default="orig", choices=["orig", "side"])
    p_corr.add_argument("--sr", type=int, default=24000)
    p_corr.add_argument("--band-low", type=float, default=620.0)
    p_corr.add_argument("--band-high", type=float, default=10600.0)
    p_corr.set_defaults(func=_cmd_attack_corr)

    p_slice = sub.add_parser("slice", help="Export normalized (and optionally slowed) WAV audition slice.")
    p_slice.add_argument("audio")
    p_slice.add_argument("--start", type=float, required=True)
    p_slice.add_argument("--end", type=float, required=True)
    p_slice.add_argument("--output", required=True)
    p_slice.add_argument("--speed", type=float, default=1.0, help="Playback speed factor (e.g. 0.7 for slower).")
    p_slice.add_argument("--gain", type=float, default=1.0)
    p_slice.add_argument("--sr", type=int, default=12000)
    p_slice.add_argument("--stereo", action="store_true")
    p_slice.set_defaults(func=_cmd_slice)

    p_rec = sub.add_parser("reconcile", help="Reconcile multi-model note JSON streams and audit playability.")
    p_rec.add_argument("--anchor", required=True, help="Path to anchor/truth JSON.")
    p_rec.add_argument("--source", action="append", required=True, help="Model stream as NAME=PATH (repeatable).")
    p_rec.add_argument("--tol", type=float, default=0.175)
    p_rec.add_argument("--min-support", type=int, default=2)
    p_rec.set_defaults(func=_cmd_reconcile)

    p_midi = sub.add_parser("verify-midi", help="Verify SMF Type 1 MIDI against canonical truth JSON.")
    p_midi.add_argument("midi")
    p_midi.add_argument("--truth", required=True)
    p_midi.add_argument("--max-error-ms", type=float, default=1.5)
    p_midi.add_argument("--ppq", type=int, default=None)
    p_midi.add_argument("--track-limit", type=int, default=None)
    p_midi.add_argument("--parity-midi", default=None, help="Optional full-score MIDI for track parity check.")
    p_midi.set_defaults(func=_cmd_verify_midi)

    p_ly = sub.add_parser("verify-lilypond", help="Verify LilyPond log for zero warnings and zero errors.")
    p_ly.add_argument("log")
    p_ly.set_defaults(func=_cmd_verify_lilypond)

    p_pdf = sub.add_parser("verify-pdf", help="Audit compiled score PDF vector purity, fonts, and margins.")
    p_pdf.add_argument("pdf")
    p_pdf.add_argument("--min-margin", type=float, default=13.0)
    p_pdf.add_argument("--min-h-margin", type=float, default=28.0)
    p_pdf.add_argument("--allow-raster", action="store_true")
    p_pdf.set_defaults(func=_cmd_verify_pdf)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
