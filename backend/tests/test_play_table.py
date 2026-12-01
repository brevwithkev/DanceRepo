import json
from pathlib import Path

import pytest

from scripts.play_table import format_play, judged, main, segment_means

FIXTURE = Path(__file__).parent / "fixtures" / "play_save_sample.json"


@pytest.fixture
def save():
    # Written by the TypeScript play code (buildPlaySave); frontend/src/play/playSave.test.ts
    # checks it still has the shape the play page saves.
    return json.loads(FIXTURE.read_text(encoding="utf-8"))


def test_judged_moves_are_scored_and_scorable(save):
    moves = save["results"]["moves"]
    assert [m["id"] for m in judged(moves)] == [0, 3, 4]


def test_segment_means_average_each_moves_mean(save):
    j = judged(save["results"]["moves"])
    means = segment_means(j)
    expected = sum(m["segmentErrorDeg"]["rightUpperArm"] for m in j) / 3
    assert means["rightUpperArm"] == pytest.approx(expected)
    # Matches the breakdown the play page computed in TypeScript.
    b = save["results"]["breakdown"]["segmentErrorDeg"]
    for seg, v in means.items():
        assert v == pytest.approx(b[seg])


def test_format_play_prints_moves_segments_breakdown_and_tilt(save):
    out = format_play(save)
    assert "total 3333 / 13333" in out
    assert "PERFECT 1" in out and "X 3" in out
    for header in ["LUpA", "RFoA", "LShi", "Tors", "timing", "motion", "lagMs"]:
        assert header in out
    assert "paused" in out and "excluded" in out and "X(unsc)" in out
    assert "Mean per segment" in out and "all judged moves" in out
    assert "lost most to pose 1  timing 1  motion 1" in out
    assert "you, countdown" in out and "coach, whole song" in out
    r3 = next(line for line in out.splitlines() if line.strip().startswith("3 "))
    assert "-300" in r3 and "0.30" in r3


def test_worst_and_summary_options(save):
    worst = format_play(save, worst=2).split("Mean per segment")[0]
    rows = [line for line in worst.splitlines() if line.strip()[:1].isdigit() and ":" in line]
    assert [r.split()[0] for r in rows] == ["6", "3"]
    assert "Moves (" not in format_play(save, summary=True)


def test_cli(capsys):
    assert main([str(FIXTURE), "--summary"]) == 0
    assert "Breakdown" in capsys.readouterr().out


def test_shows_found_and_judged_lag(save):
    out = format_play(save)
    header = next(line for line in out.splitlines() if line.lstrip().startswith("id "))
    assert header.split()[7:9] == ["lagMs", "judged"]
    assert "judged lag   on 1 moves" in out


def test_old_saves_without_judged_lag_still_print(save):
    for m in save["results"]["moves"]:
        m.pop("judgedLagMs", None)
    for k in ["meanAbsJudgedLagMs", "lagJudgedMoves"]:
        save["results"]["breakdown"].pop(k)
    save.pop("playerFrames")
    assert "judged lag   on - moves" in format_play(save)
