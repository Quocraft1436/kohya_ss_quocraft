"""Test the optional Anima launcher without starting Node, CUDA or training."""

import argparse
import json
from unittest.mock import patch

import pytest

from kohya_gui import anima_st_gui


def parse(*args):
    parser = argparse.ArgumentParser()
    anima_st_gui.add_arguments(parser)
    parser.set_defaults(
        listen="127.0.0.1",
        share=False,
        username="",
        password="",
        root_path=None,
        server_port=7860,
        inbrowser=False,
        headless=True,
    )
    return parser, parser.parse_args(args)


def test_anima_is_opt_in():
    assert parse()[1].mode == "Kohya"


@pytest.mark.parametrize("folder", ["app", "external jobs"])
def test_anima_launch(tmp_path, folder):
    for script in ("anima_train_network.py", "anima_train.py", "anima_gen.py"):
        (tmp_path / script).touch()
    parser, args = parse(
        "--mode",
        "AnimaSTGUI",
        "--anima-root",
        str(tmp_path),
        "--jobs-dir",
        "app" if folder == "app" else str(tmp_path / folder),
        "--selection",
        "my_job",
        "--prefix",
        "a_",
        "--prefix",
        "b_",
    )
    with patch("shutil.which", return_value="/bin/node"), patch("os.execve") as execute:
        anima_st_gui.launch(args, parser)
    _, argv, env = execute.call_args.args
    assert env["ANIMA_JOBS_DIR"] == ("" if folder == "app" else str(tmp_path / folder))
    assert argv[1] == str(anima_st_gui.UI / "server.js")
    assert argv[2] == "--port=7860"
    assert env["ANIMA_ROOT"] == str(tmp_path)
    assert json.loads(env["ANIMA_OPTIONS"]) == {
        "prefixes": ["a_", "b_"],
        "selection": "my_job",
        "open": False,
    }


def test_missing_default_trainer_still_launches():
    parser, args = parse("--mode", "AnimaSTGUI")
    with patch("shutil.which", return_value="/bin/node"), patch("os.execve") as execute:
        anima_st_gui.launch(args, parser)
    assert execute.called


def test_custom_anima_root_must_contain_scripts(tmp_path):
    parser, args = parse("--mode", "AnimaSTGUI", "--anima-root", str(tmp_path))
    with pytest.raises(SystemExit):
        anima_st_gui.launch(args, parser)


def test_anima_does_not_silently_ignore_gradio_auth():
    parser, args = parse("--mode", "AnimaSTGUI")
    args.username = "test"
    with pytest.raises(SystemExit):
        anima_st_gui.launch(args, parser)
