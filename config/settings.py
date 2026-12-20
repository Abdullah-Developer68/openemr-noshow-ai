"""Runtime configuration.

Every value comes from environment variables (optionally loaded from a local,
git-ignored .env file). Nothing secret is hard-coded in the source tree.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def load_dotenv(path: Path = PROJECT_ROOT / ".env") -> None:
    """Load KEY=VALUE lines into os.environ without overriding existing values."""
    if not path.exists():
        return
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip())


def _flag(value: str) -> bool:
    return value.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class Settings:
    ai_enabled: bool = True
    ai_provider: str = "lightgbm"
    model_path: str = "models/noshow_lgbm.joblib"
    timeout_ms: int = 300
    review_low: float = 0.35
    review_high: float = 0.65
    max_overbooks_per_session: int = 2
    breaker_failures: int = 5
    breaker_reset_seconds: float = 60.0
    db_path: str = "data/openemr_sim.sqlite3"
    log_path: str = "logs/ai_events.jsonl"
    remote_url: str = "http://127.0.0.1:8081/v1/predict"
    remote_api_key: str = ""
    # Per-age-band review_low (scripts/calibrate_thresholds.py); V2 default. Empty = off.
    age_thresholds_path: str = "models/age_thresholds.json"

    def __repr__(self) -> str:  # never print the API key
        shown = {k: v for k, v in self.__dict__.items() if k != "remote_api_key"}
        shown["remote_api_key"] = "***" if self.remote_api_key else ""
        return f"Settings({shown})"

    @classmethod
    def from_env(cls, env: dict[str, str] | None = None) -> Settings:
        if env is None:
            load_dotenv()
            env = dict(os.environ)
        d = cls()
        return cls(
            ai_enabled=_flag(env.get("NOSHOW_AI_ENABLED", str(d.ai_enabled))),
            ai_provider=env.get("NOSHOW_AI_PROVIDER", d.ai_provider),
            model_path=env.get("NOSHOW_MODEL_PATH", d.model_path),
            timeout_ms=int(env.get("NOSHOW_AI_TIMEOUT_MS", d.timeout_ms)),
            review_low=float(env.get("NOSHOW_REVIEW_LOW", d.review_low)),
            review_high=float(env.get("NOSHOW_REVIEW_HIGH", d.review_high)),
            max_overbooks_per_session=int(
                env.get("NOSHOW_MAX_OVERBOOKS_PER_SESSION", d.max_overbooks_per_session)
            ),
            breaker_failures=int(env.get("NOSHOW_BREAKER_FAILURES", d.breaker_failures)),
            breaker_reset_seconds=float(
                env.get("NOSHOW_BREAKER_RESET_SECONDS", d.breaker_reset_seconds)
            ),
            db_path=env.get("NOSHOW_DB_PATH", d.db_path),
            log_path=env.get("NOSHOW_LOG_PATH", d.log_path),
            remote_url=env.get("NOSHOW_REMOTE_URL", d.remote_url),
            remote_api_key=env.get("NOSHOW_REMOTE_API_KEY", d.remote_api_key),
            age_thresholds_path=env.get("NOSHOW_AGE_THRESHOLDS_PATH", d.age_thresholds_path),
        )
