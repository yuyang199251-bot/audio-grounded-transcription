"""Single-source-of-truth hard QA assertions for LilyPond, MIDI, and PDF scores."""

from __future__ import annotations

import collections
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import mido
import numpy as np


@dataclass(frozen=True)
class LilyPondLogReport:
    """Result of checking a LilyPond compilation log."""

    log_path: str
    passed: bool
    has_success: bool
    warning_count: int
    error_count: int


@dataclass(frozen=True)
class MidiVerificationReport:
    """Result of checking an SMF Type 1 MIDI file against canonical truth JSON."""

    midi_path: str
    passed: bool
    ticks_per_beat: int
    track_count: int
    duration_sec: float
    note_count: int
    pedal_cycles: int
    max_note_error_ms: float
    max_pedal_error_ms: float
    errors: tuple[str, ...]


@dataclass(frozen=True)
class PdfVerificationReport:
    """Result of auditing a compiled LilyPond vector PDF engraving."""

    pdf_path: str
    passed: bool
    page_count: int
    embedded_font_count: int
    bookmark_count: int
    min_margin_pt: float
    errors: tuple[str, ...]


def verify_lilypond_log(log_path: str | Path) -> LilyPondLogReport:
    """Verify LilyPond compilation succeeded with zero warnings and zero errors."""
    path = Path(log_path)
    text = path.read_text(encoding="utf-8", errors="replace")
    warnings = sum(1 for line in text.splitlines() if "warning:" in line.lower())
    errors = sum(1 for line in text.splitlines() if "error:" in line.lower())
    has_success = "Success:" in text
    return LilyPondLogReport(
        log_path=str(path),
        passed=(has_success and warnings == 0 and errors == 0),
        has_success=has_success,
        warning_count=warnings,
        error_count=errors,
    )


def verify_midi_against_truth(
    midi_path: str | Path,
    truth: Mapping[str, Any],
    *,
    max_time_error_ms: float = 1.5,
    expected_ppq: int | None = None,
    min_note_duration_sec: float = 0.02,
    pedal_channels: Sequence[int] = (0, 1),
    track_limit: int | None = None,
) -> MidiVerificationReport:
    """Verify a generated SMF Type 1 MIDI file against canonical truth JSON.

    Truth schema:
        {
            "notes": [{"track": 0, "pitch": 60, "on": 0.5, "off": 1.0, "vel": 80}, ...],
            "pedal": [[0.5, 1.5], ...]  # optional sustain pedal [down_sec, up_sec] cycles
        }
    """
    path = Path(midi_path)
    mf = mido.MidiFile(str(path))
    errors: list[str] = []

    if mf.type != 1:
        errors.append(f"Expected SMF Type 1, got Type {mf.type}")
    if expected_ppq is not None and mf.ticks_per_beat != expected_ppq:
        errors.append(f"Expected ticks_per_beat={expected_ppq}, got {mf.ticks_per_beat}")

    track_ticks = {sum(msg.time for msg in tr) for tr in mf.tracks}
    if len(track_ticks) != 1:
        errors.append(f"Track tick lengths differ across tracks: {sorted(track_ticks)}")

    running: dict[tuple[int, int], tuple[float, int]] = {}
    actual_notes: list[tuple[int, int, float, float, int]] = []
    pedal_events: dict[int, list[tuple[int, float]]] = collections.defaultdict(list)
    elapsed = 0.0

    for msg in mf:
        elapsed += msg.time
        if msg.type in ("note_on", "note_off"):
            key = (msg.channel, msg.note)
            if msg.type == "note_on" and msg.velocity > 0:
                if key in running:
                    errors.append(f"Overlapping note_on on channel {msg.channel} pitch {msg.note} at {elapsed:.4f}s")
                else:
                    running[key] = (elapsed, msg.velocity)
            else:
                if key not in running:
                    errors.append(f"Unmatched note_off on channel {msg.channel} pitch {msg.note} at {elapsed:.4f}s")
                else:
                    t0, vel = running.pop(key)
                    if (elapsed - t0) < min_note_duration_sec:
                        errors.append(
                            f"Note shorter than {min_note_duration_sec:.3f}s on ch {msg.channel} pitch {msg.note}: {elapsed - t0:.4f}s"
                        )
                    actual_notes.append((msg.channel, msg.note, t0, elapsed, vel))
        elif msg.type == "control_change" and msg.control == 64:
            if msg.value not in (0, 127):
                errors.append(f"Non-binary CC64 pedal value {msg.value} on channel {msg.channel}")
            pedal_events[msg.channel].append((msg.value, elapsed))

    if running:
        errors.append(f"Unclosed hanging notes at EOF: {sorted(running.keys())}")

    raw_notes = truth.get("notes", [])
    targets = sorted(
        (
            int(n["track"]),
            int(n["pitch"]),
            float(n["on"]),
            float(n["off"]),
            int(n["vel"]),
        )
        for n in raw_notes
        if track_limit is None or int(n["track"]) < track_limit
    )
    actual_sorted = sorted(actual_notes)

    max_note_err_ms = 0.0
    if len(actual_sorted) != len(targets):
        errors.append(f"Note count mismatch: MIDI has {len(actual_sorted)}, truth has {len(targets)}")
    else:
        for a, b in zip(actual_sorted, targets):
            if a[:2] != b[:2] or a[4] != b[4]:
                errors.append(f"Note identity mismatch: MIDI {a} vs truth {b}")
                break
            err_ms = max(abs(a[2] - b[2]), abs(a[3] - b[3])) * 1000.0
            if err_ms > max_note_err_ms:
                max_note_err_ms = err_ms
        if max_note_err_ms > max_time_error_ms:
            errors.append(f"Max note timing error {max_note_err_ms:.3f}ms exceeds {max_time_error_ms:.3f}ms")

    truth_pedal = truth.get("pedal", [])
    max_pedal_err_ms = 0.0
    if truth_pedal:
        for ch in pedal_channels:
            ev = pedal_events.get(ch, [])
            if len(ev) != len(truth_pedal) * 2:
                errors.append(f"Channel {ch} CC64 event count {len(ev)} != expected {len(truth_pedal) * 2}")
                continue
            for idx, (down_t, up_t) in enumerate(truth_pedal):
                v_down, t_down = ev[idx * 2]
                v_up, t_up = ev[idx * 2 + 1]
                if (v_down, v_up) != (127, 0):
                    errors.append(f"Channel {ch} pedal cycle {idx} values {(v_down, v_up)} != (127, 0)")
                err_ms = max(abs(t_down - float(down_t)), abs(t_up - float(up_t))) * 1000.0
                if err_ms > max_pedal_err_ms:
                    max_pedal_err_ms = err_ms
        if max_pedal_err_ms > max_time_error_ms:
            errors.append(f"Max pedal timing error {max_pedal_err_ms:.3f}ms exceeds {max_time_error_ms:.3f}ms")

    return MidiVerificationReport(
        midi_path=str(path),
        passed=(len(errors) == 0),
        ticks_per_beat=mf.ticks_per_beat,
        track_count=len(mf.tracks),
        duration_sec=float(mf.length),
        note_count=len(actual_sorted),
        pedal_cycles=len(truth_pedal),
        max_note_error_ms=round(max_note_err_ms, 4),
        max_pedal_error_ms=round(max_pedal_err_ms, 4),
        errors=tuple(errors),
    )


def verify_midi_track_parity(
    part_midi_path: str | Path,
    full_score_midi_path: str | Path,
    *,
    shared_track_indices: Sequence[int] = (1, 2),
) -> tuple[bool, list[str]]:
    """Verify shared tracks (and tempo/key meta track events) match exactly between part & full MIDI."""
    part = mido.MidiFile(str(part_midi_path))
    full = mido.MidiFile(str(full_score_midi_path))
    errors: list[str] = []

    if part.ticks_per_beat != full.ticks_per_beat:
        errors.append(f"PPQ mismatch: {part.ticks_per_beat} vs {full.ticks_per_beat}")

    part_meta = [m for m in part.tracks[0] if m.type != "track_name"]
    full_meta = [m for m in full.tracks[0] if m.type != "track_name"]
    if part_meta != full_meta:
        errors.append("Track 0 meta events (tempo/time/key signatures/markers) differ between part and full score")

    for idx in shared_track_indices:
        if idx >= len(part.tracks) or idx >= len(full.tracks):
            errors.append(f"Track index {idx} out of range")
            continue
        if part.tracks[idx] != full.tracks[idx]:
            errors.append(f"Shared track {idx} differs between part MIDI and full-score MIDI")

    return len(errors) == 0, errors


def verify_pdf_engraving(
    pdf_path: str | Path,
    *,
    min_margin_pt: float = 13.0,
    min_horizontal_margin_pt: float = 28.0,
    require_vector_only: bool = True,
    expected_page_size_pt: tuple[float, float] | None = (595.276, 841.89),
) -> PdfVerificationReport:
    """Audit a compiled score PDF for vector engraving, embedded fonts, and safe print margins."""
    try:
        import fitz  # PyMuPDF
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("PyMuPDF is required for verify_pdf_engraving (pip install 'audio-grounded-transcription[pdf]')") from exc

    path = Path(pdf_path)
    doc = fitz.open(str(path))
    errors: list[str] = []
    font_xrefs: set[int] = set()
    worst_margin = float("inf")

    try:
        bookmarks = doc.get_toc(simple=False)
        for page_idx, page in enumerate(doc):
            w, h = page.rect.width, page.rect.height
            if expected_page_size_pt is not None:
                ew, eh = expected_page_size_pt
                if abs(w - ew) > 1.0 or abs(h - eh) > 1.0:
                    errors.append(f"Page {page_idx + 1} size ({w:.1f}x{h:.1f}pt) differs from expected ({ew:.1f}x{eh:.1f}pt)")

            if require_vector_only and len(page.get_images()) > 0:
                errors.append(f"Page {page_idx + 1} embeds {len(page.get_images())} raster images (expected vector-only)")

            for font_info in page.get_fonts():
                font_xrefs.add(font_info[0])

            pm = page.get_pixmap(dpi=144, colorspace=fitz.csGRAY, alpha=False)
            arr = np.frombuffer(pm.samples, dtype=np.uint8).reshape(pm.height, pm.width)
            ys, xs = np.where(arr < 180)
            if len(ys) > 0:
                scale = 144.0 / 72.0
                left_pt = float(xs.min()) / scale
                top_pt = float(ys.min()) / scale
                right_pt = float(w - xs.max() / scale)
                bottom_pt = float(h - ys.max() / scale)
                page_min = min(left_pt, top_pt, right_pt, bottom_pt)
                worst_margin = min(worst_margin, page_min)
                if page_min < min_margin_pt:
                    errors.append(f"Page {page_idx + 1} margin {page_min:.1f}pt < {min_margin_pt:.1f}pt")
                if min(left_pt, right_pt) < min_horizontal_margin_pt:
                    errors.append(
                        f"Page {page_idx + 1} horizontal margin {min(left_pt, right_pt):.1f}pt < {min_horizontal_margin_pt:.1f}pt"
                    )

        for xref in sorted(font_xrefs):
            extracted = doc.extract_font(xref)
            if not extracted[-1] or len(extracted[-1]) < 100:
                errors.append(f"Font xref {xref} is not properly embedded")

        return PdfVerificationReport(
            pdf_path=str(path),
            passed=(len(errors) == 0),
            page_count=len(doc),
            embedded_font_count=len(font_xrefs),
            bookmark_count=len(bookmarks),
            min_margin_pt=0.0 if worst_margin == float("inf") else round(worst_margin, 2),
            errors=tuple(errors),
        )
    finally:
        doc.close()
