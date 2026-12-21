import json
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import pytest
from streamlit.testing.v1 import AppTest

from rag_qa import main

ROOT = Path(__file__).resolve().parents[1]


def test_cli_outside_project(tmp_path):
    result = subprocess.run(
        [
            sys.executable,
            str(ROOT / "rag_qa.py"),
            "--question",
            "Who created Python?",
            "--json",
            "--top-k",
            "1",
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=True,
    )
    data = json.loads(result.stdout)
    assert data["mode"] == "extractive" and len(data["passages"]) == 1
    assert "Guido van Rossum" in data["passages"][0]["text"]
    assert not (tmp_path / "documents").exists()


def test_cli_options(tmp_path, capsys):
    (tmp_path / "broken.txt").write_bytes(b"\xff")
    (tmp_path / "sample.txt").write_bytes(b"Timber and stone")
    with patch("rag.providers.urlopen", side_effect=TimeoutError):
        code = main(
            ["--docs", str(tmp_path), "--question", "timber", "--backend", "ollama", "--json"]
        )
    streams = capsys.readouterr()
    assert code == 1 and "UTF-8" in streams.err
    assert json.loads(streams.out)["status"] == "provider_error"


@pytest.mark.parametrize(
    "opts", [["--json"], ["--top-k", "0"], ["--question", "  "], ["--retriever", "bogus"]]
)
def test_bad_arguments(opts):
    with pytest.raises(SystemExit) as e:
        main(opts)
    assert e.value.code == 2


def test_chat_exit(capsys):
    with patch("builtins.input", side_effect=["", "What is RAG?", "exit"]):
        assert main([]) == 0
    assert "machine_learning_basics.txt" in capsys.readouterr().out


def test_ui_upload_and_reset(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "dummy")
    with patch("rag.providers.urlopen") as call:
        app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=40).run()
        assert not app.exception
        app.file_uploader[0].upload("note.txt", b"Orchid petals are purple.", "text/plain").run()
        app.text_input(key="question").set_value("orchid").run()
        next(b for b in app.button if b.label == "Search").click().run()
        assert not app.exception
        assert app.session_state.result["passages"][0]["source"] == "note.txt"
        assert len(app.session_state.result["passages"]) == 1
        next(b for b in app.button if b.label == "Clear session").click().run()
        assert not app.exception and "result" not in app.session_state
        assert all(p.source.name != "note.txt" for p in app.session_state.index.chunks)
        call.assert_not_called()
