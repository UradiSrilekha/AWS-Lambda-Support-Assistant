"""UI smoke test with Streamlit's headless AppTest (uses the real index in ./chroma_db)."""
import pytest
from pathlib import Path

from streamlit.testing.v1 import AppTest

from rag_assistant import config

APP = str(Path(__file__).resolve().parent.parent / "app.py")


@pytest.fixture(scope="module", autouse=True)
def built_index():
    from rag_assistant.data_ingestion import ingest
    if not (config.CHROMA_PATH / "index_manifest.json").exists():
        ingest()


def test_app_answers_and_shows_sources():
    at = AppTest.from_file(APP, default_timeout=60).run()
    assert not at.exception
    at.chat_input[0].set_value("What is the default size of /tmp ephemeral storage?").run()
    assert not at.exception
    roles = [m.name for m in at.chat_message]
    assert roles == ["user", "assistant"]
    assert "512" in at.chat_message[1].markdown[0].value


def test_app_refuses_out_of_domain():
    at = AppTest.from_file(APP, default_timeout=60).run()
    at.chat_input[0].set_value("What's the weather like today?").run()
    assert "don't have enough information" in at.chat_message[1].markdown[0].value
