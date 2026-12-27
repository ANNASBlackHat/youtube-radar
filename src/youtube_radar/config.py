"""Configuration loading and validation for YouTube Radar."""

from __future__ import annotations

from pathlib import Path
import os
from typing import Literal

import yaml
from dotenv import load_dotenv
from pydantic import BaseModel, Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ENV_PATH = PROJECT_ROOT / ".env"
DEFAULT_NICHES_PATH = PROJECT_ROOT / "config" / "niches.yaml"


class DiscoveryConfig(BaseModel):
    """Time windows controlling discovery and snapshot freshness."""

    published_after_hours: int = Field(default=48, gt=0)
    snapshot_max_age_hours: int = Field(default=72, gt=0)


class FiltersConfig(BaseModel):
    """Loose Step 1 channel-size and age filter defaults."""

    small_channel_max_subs: int = Field(default=10_000, gt=0)
    medium_channel_min_subs: int = Field(default=10_000, ge=0)
    medium_channel_max_subs: int = Field(default=100_000, gt=0)
    large_channel_min_subs: int = Field(default=100_000, gt=0)
    large_channel_max_median_views: int = Field(default=15_000, gt=0)
    new_channel_max_age_days: int = Field(default=60, gt=0)

    @model_validator(mode="after")
    def validate_tiers(self) -> FiltersConfig:
        if self.medium_channel_min_subs > self.medium_channel_max_subs:
            raise ValueError(
                "medium_channel_min_subs must be <= medium_channel_max_subs"
            )
        if self.large_channel_min_subs < self.medium_channel_max_subs:
            raise ValueError(
                "large_channel_min_subs must be >= medium_channel_max_subs"
            )
        return self


class NicheConfig(BaseModel):
    """Configuration for a single tracked YouTube niche."""

    name: str = ""
    language: str = Field(default="en", min_length=1)
    format: Literal["long", "short", "any"] = "long"
    seed_keywords: list[str]
    templates: list[str] = Field(default_factory=list)
    blocklist_terms: list[str] = Field(default_factory=list)
    discovery: DiscoveryConfig = Field(default_factory=DiscoveryConfig)
    filters: FiltersConfig = Field(default_factory=FiltersConfig)
    ttl_days: int = Field(default=30, gt=0)

    @field_validator("language")
    @classmethod
    def validate_language(cls, value: str) -> str:
        cleaned = value.strip().lower()
        if not cleaned:
            raise ValueError("language must not be empty")
        return cleaned

    @field_validator("seed_keywords")
    @classmethod
    def validate_seed_keywords(cls, value: list[str]) -> list[str]:
        cleaned = [item.strip() for item in value if item and item.strip()]
        if not cleaned:
            raise ValueError("seed_keywords must contain at least one non-empty keyword")
        return cleaned

    @field_validator("templates", "blocklist_terms")
    @classmethod
    def clean_string_list(cls, value: list[str]) -> list[str]:
        return [item.strip() for item in value if item and item.strip()]


class Settings(BaseSettings):
    """Environment-backed runtime settings loaded from .env and process env."""

    model_config = SettingsConfigDict(
        env_file=None,
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    youtube_api_key: str = ""
    mongodb_uri: str = ""
    mongodb_db_name: str = "youtube_radar"
    telegram_token: str = ""
    telegram_chat_id: str = ""
    telegram_use_webhook: bool = False
    gemini_api_key: str = ""
    gemini_model: str = "gemini-flash-lite-latest"
    monid_api_key: str = ""
    munid_api_key: str = ""

    @model_validator(mode="after")
    def _alias_munid_key(self) -> Settings:
        if not self.monid_api_key and self.munid_api_key:
            self.monid_api_key = self.munid_api_key
        return self

    @field_validator(
        "youtube_api_key",
        "mongodb_uri",
        "mongodb_db_name",
        "telegram_token",
        "telegram_chat_id",
        "gemini_api_key",
        "gemini_model",
        "monid_api_key",
        "munid_api_key",
        mode="before",
    )
    @classmethod
    def coerce_none_to_empty(cls, value: object) -> str:
        if value is None:
            return ""
        return str(value).strip()

    def missing_live_keys(
        self,
        *,
        require_youtube: bool = True,
        require_mongodb: bool = True,
        require_telegram: bool = False,
        require_gemini: bool = False,
    ) -> list[str]:
        """Return names of required environment variables that are unset/blank."""
        checks = [
            (require_youtube, "YOUTUBE_API_KEY", self.youtube_api_key),
            (require_mongodb, "MONGODB_URI", self.mongodb_uri),
            (require_telegram, "TELEGRAM_TOKEN", self.telegram_token),
            (require_telegram, "TELEGRAM_CHAT_ID", self.telegram_chat_id),
            (require_gemini, "GEMINI_API_KEY", self.gemini_api_key),
        ]
        return [name for required, name, val in checks if required and not val]

    def validate_live_run(
        self,
        *,
        require_youtube: bool = True,
        require_mongodb: bool = True,
        require_telegram: bool = False,
        require_gemini: bool = False,
    ) -> None:
        """Raise ValueError if keys required for a live run are missing."""
        missing = self.missing_live_keys(
            require_youtube=require_youtube,
            require_mongodb=require_mongodb,
            require_telegram=require_telegram,
            require_gemini=require_gemini,
        )
        if missing:
            raise ValueError(
                f"Missing required environment variable(s) for live run: {', '.join(missing)}"
            )


class AppConfig(BaseModel):
    """Combined application settings and niche definitions."""

    settings: Settings = Field(default_factory=Settings)
    default_niche: str | None = None
    niches: dict[str, NicheConfig] = Field(default_factory=dict)

    @model_validator(mode="after")
    def validate_default_niche(self) -> AppConfig:
        if self.default_niche is not None and self.default_niche not in self.niches:
            raise ValueError(
                f"default_niche '{self.default_niche}' not found in niches: "
                f"{', '.join(sorted(self.niches))}"
            )
        return self

    def get_niche(self, key: str | None = None) -> NicheConfig:
        """Look up a niche config by key, falling back to default_niche."""
        niche_key = key or self.default_niche
        if not niche_key:
            raise KeyError("No niche key provided and default_niche is not set")
        if niche_key not in self.niches:
            raise KeyError(
                f"Unknown niche '{niche_key}'. Available: {', '.join(sorted(self.niches))}"
            )
        return self.niches[niche_key]


_KAGGLE_SECRET_KEYS = (
    "YOUTUBE_API_KEY",
    "MONGODB_URI",
    "MONGODB_DB_NAME",
    "TELEGRAM_TOKEN",
    "TELEGRAM_CHAT_ID",
    "GEMINI_API_KEY",
    "GEMINI_MODEL",
    "MONID_API_KEY",
    "MUNID_API_KEY",
)


def is_kaggle_environment() -> bool:
    """Return True when running inside a Kaggle Notebook environment."""
    return bool(os.environ.get("KAGGLE_KERNEL_RUN_TYPE")) or Path("/kaggle/working").is_dir()


def _load_kaggle_secrets(*, override: bool = False) -> None:
    """Populate environment variables from Kaggle UserSecretsClient when available."""
    if not is_kaggle_environment():
        return
    try:
        from kaggle_secrets import UserSecretsClient  # type: ignore[import-not-found]
    except ImportError:
        return
    try:
        client = UserSecretsClient()
    except Exception:
        return
    for key in _KAGGLE_SECRET_KEYS:
        if not override and os.environ.get(key):
            continue
        try:
            value = client.get_secret(key)
        except Exception:
            continue
        if value is not None and str(value).strip():
            os.environ[key] = str(value).strip()


def load_settings(
    env_file: Path | str | None = DEFAULT_ENV_PATH,
    *,
    override: bool = False,
) -> Settings:
    """Load environment settings from Kaggle secrets (if on Kaggle), .env, and process env."""
    _load_kaggle_secrets(override=override)
    resolved_env: Path | None = None
    if env_file is not None:
        candidate = Path(env_file)
        if candidate.is_file():
            load_dotenv(dotenv_path=candidate, override=override)
            resolved_env = candidate
    return Settings(_env_file=resolved_env)


def _load_niches_document(
    config_path: Path | str = DEFAULT_NICHES_PATH,
) -> tuple[str | None, dict[str, NicheConfig]]:
    path = Path(config_path)
    if not path.is_file():
        raise FileNotFoundError(f"Niches config file not found: {path}")

    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Invalid YAML structure in {path}: expected a mapping")

    raw_niches = raw.get("niches")
    if not isinstance(raw_niches, dict) or not raw_niches:
        raise ValueError(f"Invalid niches config in {path}: 'niches' must be a non-empty mapping")

    niches = {
        str(key): NicheConfig.model_validate(value)
        for key, value in raw_niches.items()
    }
    default_niche = raw.get("default_niche")
    if default_niche is not None:
        default_niche = str(default_niche)
    return default_niche, niches


def load_niches(config_path: Path | str = DEFAULT_NICHES_PATH) -> dict[str, NicheConfig]:
    """Load all niche definitions from a YAML config file."""
    _, niches = _load_niches_document(config_path)
    return niches


def load_config(
    niches_path: Path | str = DEFAULT_NICHES_PATH,
    env_file: Path | str | None = DEFAULT_ENV_PATH,
    *,
    override_env: bool = False,
) -> AppConfig:
    """Load both .env settings and config/niches.yaml into an AppConfig."""
    settings = load_settings(env_file=env_file, override=override_env)
    default_niche, niches = _load_niches_document(niches_path)
    if default_niche is None and len(niches) == 1:
        default_niche = next(iter(niches))
    return AppConfig(
        settings=settings,
        default_niche=default_niche,
        niches=niches,
    )
