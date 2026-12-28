"""tools/test/replay_ab.py: the runs' order, what it reads of a replay's log and its verdict.

Usage: uv run pytest tests/tools/test/test_replay_ab.py
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

SOURCE = Path(__file__).resolve().parents[3] / "tools/test/replay_ab.py"
spec = importlib.util.spec_from_file_location("replay_ab", SOURCE)
assert spec and spec.loader
ab = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ab)


def test_each_pair_starts_with_the_other_side() -> None:
    assert ab.order(3) == list("ABBAAB")


def test_verdict_with_its_noise() -> None:
    a = [10.0, 10.2, 9.9, 10.1]
    assert "B faster" in ab.verdict(a, [x - 1 + d for x, d in zip(a, (0, 0.1, -0.1, 0))])
    assert "no difference past the noise" in ab.verdict(a, [10.3, 9.8, 10.1, 9.9])
    assert "too few to judge" in ab.verdict([10.0], [9.0])


def test_reads_the_times_of_a_log() -> None:
    log = (
        "[host] cap: frame 1857: submits 23024.9 ms (CPU 18208.8 ms)\n"
        "[host] cap: frame 1858: submits 534.6 ms (CPU 286.0 ms)\n[host] cap: frame 1859: submits 448.1 ms (CPU 270.0 ms)\n"
        "[host] vk: GPU ms per frame by pass size and compute program at frame 1860 (all 3211.01; compute 1.74 in 119.0 "
        "dispatches); outside 3199.95; 1280x720 5.25 (11.5 passes)\n"
        "replay: f: state 7.7 s (4160 MiB of memory), 8 submits replayed in 200.0 ms, 4 presents, 0 validation errors\n"
    )
    assert ab.times(log) == {"cpu": 278.0, "wall": 491.35, "gpu": 11.06}
    assert ab.times("FATAL") == {}


def test_a_replay_in_chunks_is_timed_without_the_clock_that_keeps_it_serial(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MKW_PASS_TIMING", "1")
    assert ab.clocks("par") == {"MKW_PASS_TIMING": "0", "MKW_TRACE": "perf"}
    assert ab.clocks("serial") == {"MKW_PASS_TIMING": "1"}
    log = (
        "[host] cap: frame 1: submits 900.0 ms (CPU 800.0 ms), GPU busy 90.00 ms (4 parts timed, 0 not)\n"
        "[host] cap: frame 2: submits 40.0 ms (CPU 30.0 ms), GPU busy 12.00 ms (4 parts timed, 0 not)\n"
        "[host] cap: frame 3: submits 42.0 ms (CPU 32.0 ms), GPU busy 13.00 ms (4 parts timed, 0 not)\n"
        "replay: f: state 7.7 s (4160 MiB of memory), 8 submits replayed in 200.0 ms, 3 presents, 0 validation errors\n"
    )
    assert ab.times(log) == {"cpu": 31.0, "wall": 41.0, "gpu": 12.5}


def test_a_replay_that_stayed_serial_is_an_error(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    line = "[host] perf: replay in chunks: {} submissions (0.0 chunks, 0 draws each)\n"
    end = "replay: f: 8 submits replayed in 200.0 ms, 3 presents\n"
    (tmp_path / "ab-A").mkdir()
    monkeypatch.setattr(ab.subprocess, "run", lambda *a, **k: ab.subprocess.CompletedProcess(a, 0, "", ""))
    log = tmp_path / "ab-A/par.log"
    log.write_text(line.format(0) + end)
    with pytest.raises(SystemExit, match="no submission went in chunks"):
        ab.replay(tmp_path, "ab-A", [], None, "par")
    log.write_text(line.format(4) + line.format(0) + end)  # the count starts again after each line
    assert ab.replay(tmp_path, "ab-A", [], None, "par").endswith(end)


def test_a_serial_replay_refuses_the_settings_of_chunks(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    ran: list[str] = []
    monkeypatch.setattr(ab, "replay", lambda *a: ran.append(a[-1]) or "")
    monkeypatch.setattr("sys.argv", ["replay_ab.py", "race", "--b", "MKW_REPLAY_PAR_COST=1", "--pairs", "0"])
    with pytest.raises(SystemExit):
        ab.main()
    assert not ran and "add --par" in capsys.readouterr().err
    monkeypatch.setattr("sys.argv", ["replay_ab.py", "race", "--par", "--b", "MKW_REPLAY_PAR_COST=1", "--pairs", "0"])
    ab.main()
    assert ran == ["par", "par"]
