import pytest

from avlingua.cli import build_parser, main


def test_info_command(capsys):
    assert main(["info"]) == 0
    out = capsys.readouterr().out
    assert "avlingua" in out
    assert "qformer" in out


def test_demo_command(capsys):
    assert main(["demo", "-q", "画面里有什么？", "--projector", "linear"]) == 0
    out = capsys.readouterr().out
    assert "回答" in out


def test_caption_command(capsys):
    assert main(["caption", "--projector", "qformer", "--max-new-tokens", "20"]) == 0
    out = capsys.readouterr().out
    assert out.strip()


