import json
from pathlib import Path

from audio_grounded_transcription.cli import main


def test_cli_verify_lilypond_and_reconcile(tmp_path: Path, capsys):
    log = tmp_path / "build.log"
    log.write_text("Success: compilation successfully completed\n", encoding="utf-8")

    rc = main(["verify-lilypond", str(log)])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["passed"] is True

    anchor = tmp_path / "anchor.json"
    s1 = tmp_path / "s1.json"
    s2 = tmp_path / "s2.json"
    payload = {"notes": [{"pitch": 60, "on": 0.5, "off": 1.0, "vel": 80, "track": 0}]}
    for p in (anchor, s1, s2):
        p.write_text(json.dumps(payload), encoding="utf-8")

    rc2 = main(["reconcile", "--anchor", str(anchor), "--source", f"kong={s1}", "--source", f"transkun={s2}"])
    assert rc2 == 0
    rec_out = json.loads(capsys.readouterr().out)
    assert rec_out["conflict_count"] == 0
    assert rec_out["playability_issue_count"] == 0
