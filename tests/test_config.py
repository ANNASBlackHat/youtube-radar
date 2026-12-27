"""Unit tests for YouTube Radar configuration loading and validation."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from youtube_radar import AppConfig, NicheConfig, Settings, load_config, load_niches, load_settings

REPO_ROOT = Path(__file__).resolve().parents[1]
NICHES_PATH = REPO_ROOT / "config" / "niches.yaml"

ENV_KEYS = (
    "YOUTUBE_API_KEY",
    "MONGODB_URI",
    "MONGODB_DB_NAME",
    "TELEGRAM_TOKEN",
    "TELEGRAM_CHAT_ID",
    "GEMINI_API_KEY",
)


def _clear_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for key in ENV_KEYS:
        monkeypatch.delenv(key, raising=False)


def test_load_niches_space_science_defaults() -> None:
    niches = load_niches(NICHES_PATH)
    assert "space_science" in niches

    niche = niches["space_science"]
    assert isinstance(niche, NicheConfig)
    assert niche.language == "en"
    assert niche.format == "long"
    assert niche.seed_keywords == [
        "falling into a black hole",
        "planet where it rains glass",
        "rogue planet",
        "dark matter might not exist",
        "what lives under Europa's ice",
        "James Webb discovery",
        "what if the Sun disappeared",
    ]
    assert niche.templates == [
        "what if you fell into {object}",
        "why can't we go to {place}",
        "what {probe} actually saw",
        "scariest {place} in space",
        "where did {thing} come from",
        "the {topic} paradox",
        "physics of {topic}",
        "unsolved mystery of {topic}",
        "why {topic} breaks physics",
        "how {topic} actually works",
    ]
    assert niche.blocklist_terms == ["flat earth", "astrology"]
    assert niche.discovery.published_after_hours == 48
    assert niche.discovery.snapshot_max_age_hours == 72
    assert niche.filters.small_channel_max_subs == 10_000
    assert niche.filters.medium_channel_min_subs == 10_000
    assert niche.filters.medium_channel_max_subs == 100_000
    assert niche.filters.large_channel_min_subs == 100_000
    assert niche.filters.large_channel_max_median_views == 15_000
    assert niche.filters.new_channel_max_age_days == 60
    assert niche.ttl_days == 30


def test_load_config_offline_allows_missing_optional_keys(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _clear_env(monkeypatch)
    missing_env = tmp_path / "does_not_exist.env"

    cfg = load_config(niches_path=NICHES_PATH, env_file=missing_env)
    assert isinstance(cfg, AppConfig)
    assert cfg.default_niche == "space_science"
    assert cfg.get_niche().language == "en"
    assert cfg.get_niche("space_science").format == "long"

    assert isinstance(cfg.settings, Settings)
    assert cfg.settings.youtube_api_key == ""
    assert cfg.settings.mongodb_uri == ""
    assert cfg.settings.telegram_token == ""
    assert cfg.settings.telegram_chat_id == ""
    assert cfg.settings.gemini_api_key == ""

    with pytest.raises(ValueError, match="YOUTUBE_API_KEY"):
        cfg.settings.validate_live_run()


def test_load_settings_from_dotenv_file(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _clear_env(monkeypatch)
    env_file = tmp_path / ".env"
    env_file.write_text(
        "\n".join(
            [
                "YOUTUBE_API_KEY=test-yt-key",
                "MONGODB_URI=mongodb://localhost:27017/youtube_radar",
                "TELEGRAM_TOKEN=test-tg-token",
                "TELEGRAM_CHAT_ID=123456",
                "GEMINI_API_KEY=test-gemini-key",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    settings = load_settings(env_file=env_file, override=True)
    assert settings.youtube_api_key == "test-yt-key"
    assert settings.mongodb_uri == "mongodb://localhost:27017/youtube_radar"
    assert settings.telegram_token == "test-tg-token"
    assert settings.telegram_chat_id == "123456"
    assert settings.gemini_api_key == "test-gemini-key"

    settings.validate_live_run(require_telegram=True, require_gemini=True)


def test_niche_validation_rejects_empty_seed_keywords() -> None:
    with pytest.raises(ValidationError, match="seed_keywords"):
        NicheConfig(language="en", format="long", seed_keywords=["   "])


def test_validate_live_run_reports_missing_optional_groups(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_env(monkeypatch)
    settings = Settings(
        youtube_api_key="yt-key",
        mongodb_uri="mongodb://localhost:27017",
    )
    settings.validate_live_run()
    with pytest.raises(ValueError, match="TELEGRAM_TOKEN"):
        settings.validate_live_run(require_telegram=True)
    with pytest.raises(ValueError, match="GEMINI_API_KEY"):
        settings.validate_live_run(require_gemini=True)


def test_get_niche_raises_for_unknown_key() -> None:
    cfg = load_config(niches_path=NICHES_PATH, env_file=None)
    with pytest.raises(KeyError, match="unknown_niche"):
        cfg.get_niche("unknown_niche")


def test_load_settings_reads_kaggle_secrets_when_detected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import sys
    import types

    _clear_env(monkeypatch)
    monkeypatch.setenv("KAGGLE_KERNEL_RUN_TYPE", "Batch")

    class _FakeUserSecretsClient:
        def get_secret(self, label: str) -> str:
            secrets = {
                "YOUTUBE_API_KEY": "kaggle-yt-key",
                "MONGODB_URI": "mongodb+srv://kaggle-user:pass@cluster.mongodb.net/",
                "MUNID_API_KEY": "kaggle-monid-key",
            }
            if label not in secrets:
                raise KeyError(label)
            return secrets[label]

    fake_mod = types.ModuleType("kaggle_secrets")
    fake_mod.UserSecretsClient = _FakeUserSecretsClient  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "kaggle_secrets", fake_mod)

    settings = load_settings(env_file=None)
    assert settings.youtube_api_key == "kaggle-yt-key"
    assert settings.mongodb_uri == "mongodb+srv://kaggle-user:pass@cluster.mongodb.net/"
    assert settings.monid_api_key == "kaggle-monid-key"
    assert settings.telegram_token == ""
    assert settings.gemini_model == "gemini-flash-lite-latest"
