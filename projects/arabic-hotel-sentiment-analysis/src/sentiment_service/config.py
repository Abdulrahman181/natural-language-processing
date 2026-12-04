from dataclasses import dataclass
import os
from pathlib import Path


@dataclass(frozen=True)
class Settings:
    model_path: Path = Path(os.getenv("MODEL_PATH", "artifacts/tfidf_svm.joblib"))
    model_version: str = os.getenv("MODEL_VERSION", "tfidf-svm-v1")
    max_batch_size: int = int(os.getenv("MAX_BATCH_SIZE", "100"))
    model_sha256: str = os.getenv("MODEL_SHA256", "").strip().lower()
    log_level: str = os.getenv("LOG_LEVEL", "INFO")

    def __post_init__(self) -> None:
        if self.max_batch_size < 1:
            raise ValueError("MAX_BATCH_SIZE must be positive")
        if self.model_sha256 and not __import__("re").fullmatch(r"[0-9a-f]{64}", self.model_sha256):
            raise ValueError("MODEL_SHA256 must be a 64-character lowercase SHA-256 digest")


settings = Settings()
