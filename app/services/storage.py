"""
Storage service.

Abstracts where files live so the rest of the app never cares whether
we're on local disk (dev, no Docker) or S3/MinIO (production).

Two backends:
  - LocalStorage: writes to ./storage/<key>  (default)
  - S3Storage:    writes to a MinIO/AWS S3 bucket

Both expose the same interface:
  - save_bytes(key, data) -> stores raw bytes
  - load_bytes(key) -> returns raw bytes
  - exists(key) -> bool
  - delete(key) -> None
"""

from __future__ import annotations

import os
from abc import ABC, abstractmethod
from pathlib import Path

from app.core.config import settings
from app.core.logging import get_logger

log = get_logger(__name__)


class StorageBackend(ABC):
    @abstractmethod
    def save_bytes(self, key: str, data: bytes) -> str: ...

    @abstractmethod
    def load_bytes(self, key: str) -> bytes: ...

    @abstractmethod
    def exists(self, key: str) -> bool: ...

    @abstractmethod
    def delete(self, key: str) -> None: ...


class LocalStorage(StorageBackend):
    """Stores files under settings.LOCAL_STORAGE_DIR. Zero external deps."""

    def __init__(self, base_dir: str):
        self.base = Path(base_dir).resolve()
        self.base.mkdir(parents=True, exist_ok=True)
        log.info(f"LocalStorage initialised at {self.base}")

    def _path(self, key: str) -> Path:
        # Normalise the key into a safe path inside base dir.
        p = (self.base / key).resolve()
        if not str(p).startswith(str(self.base)):
            raise ValueError(f"Unsafe storage key: {key}")
        p.parent.mkdir(parents=True, exist_ok=True)
        return p

    def save_bytes(self, key: str, data: bytes) -> str:
        path = self._path(key)
        path.write_bytes(data)
        return key

    def load_bytes(self, key: str) -> bytes:
        return self._path(key).read_bytes()

    def exists(self, key: str) -> bool:
        return self._path(key).exists()

    def delete(self, key: str) -> None:
        path = self._path(key)
        if path.exists():
            path.unlink()


class S3Storage(StorageBackend):
    """Stores files in a MinIO/AWS S3 bucket. Used in Docker/production."""

    def __init__(self):
        import boto3  # imported lazily so local mode needs no boto3 at runtime

        self.client = boto3.client(
            "s3",
            endpoint_url=settings.S3_ENDPOINT_URL,
            aws_access_key_id=settings.S3_ACCESS_KEY,
            aws_secret_access_key=settings.S3_SECRET_KEY,
            region_name=settings.S3_REGION,
        )
        self.bucket = settings.S3_BUCKET
        self._ensure_bucket()
        log.info(f"S3Storage initialised, bucket={self.bucket}")

    def _ensure_bucket(self) -> None:
        from botocore.exceptions import ClientError
        try:
            self.client.head_bucket(Bucket=self.bucket)
        except ClientError:
            self.client.create_bucket(Bucket=self.bucket)
            log.info(f"Created bucket {self.bucket}")

    def save_bytes(self, key: str, data: bytes) -> str:
        self.client.put_object(Bucket=self.bucket, Key=key, Body=data)
        return key

    def load_bytes(self, key: str) -> bytes:
        obj = self.client.get_object(Bucket=self.bucket, Key=key)
        return obj["Body"].read()

    def exists(self, key: str) -> bool:
        from botocore.exceptions import ClientError
        try:
            self.client.head_object(Bucket=self.bucket, Key=key)
            return True
        except ClientError:
            return False

    def delete(self, key: str) -> None:
        self.client.delete_object(Bucket=self.bucket, Key=key)


# ── Singleton selection based on config ────────────────────
def _build_storage() -> StorageBackend:
    if settings.STORAGE_BACKEND == "s3":
        return S3Storage()
    return LocalStorage(settings.LOCAL_STORAGE_DIR)


storage: StorageBackend = _build_storage()
