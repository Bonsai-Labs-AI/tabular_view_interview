"""Settings loading."""
from __future__ import annotations

from app.config import Settings


def test_settings_ignore_retired_keys_in_env_file(tmp_path):
    """An existing .env may still carry TAVILY_API_KEY; that must not break startup."""
    env = tmp_path / ".env"
    env.write_text("OPENAI_API_KEY=sk-test\nTAVILY_API_KEY=tvly-old\n", encoding="utf-8")

    settings = Settings(_env_file=env)

    assert settings.openai_api_key == "sk-test"
    assert not hasattr(settings, "tavily_api_key")
