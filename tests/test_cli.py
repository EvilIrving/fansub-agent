"""Tests for CLI parsing, enum validation, and help exit behavior."""

from __future__ import annotations

import pytest

from fansub_agent.cli.main import build_parser, run


def test_cli_interleaved_flags_and_help_exit_zero() -> None:
    parser = build_parser()
    ns = parser.parse_args(["run", "video.mp4", "-l", "ko", "--mode", "raw", "--skip-web-verify"])
    assert ns.video == "video.mp4"
    assert ns.lang == "ko"
    assert ns.skip_web_verify is True

    with pytest.raises(SystemExit) as exc:
        run(["run", "-h"])
    assert exc.value.code == 0


def test_cli_rejects_invalid_enums() -> None:
    parser = build_parser()
    with pytest.raises(SystemExit) as exc1:
        parser.parse_args(["build", "-w", "wd", "-g", "g.json", "-o", "o.ass", "--mode", "bogus"])
    assert exc1.value.code == 2

    with pytest.raises(SystemExit) as exc2:
        parser.parse_args(["build", "-w", "wd", "-g", "g.json", "-o", "o.ass", "--source-sub", "bogus"])
    assert exc2.value.code == 2

    with pytest.raises(SystemExit) as exc3:
        parser.parse_args(["cloud", "run-audio", "-w", "wd", "--gpu", "RTX4090"])
    assert exc3.value.code == 2
