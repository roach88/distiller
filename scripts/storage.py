#!/usr/bin/env python3
"""
Storage adapters for training data output.

Supports S3 with a common interface.

Usage:
    # S3 storage
    storage = S3Storage("my-bucket", "training-data/")
    storage.save("training.jsonl", data)
"""

import hashlib
import os
import socket
from abc import ABC, abstractmethod
from pathlib import Path


def get_machine_id() -> str:
    """Get a pseudonymous identifier for this machine (hashed, not raw username/hostname)."""
    username = os.environ.get("USER", os.environ.get("USERNAME", "unknown"))
    hostname = socket.gethostname().split(".")[0]
    raw = f"{username}-{hostname}"
    return hashlib.sha256(raw.encode()).hexdigest()[:12]


class StorageAdapter(ABC):
    """Abstract base class for storage adapters."""

    @abstractmethod
    def save(self, filename: str, data: bytes) -> str:
        """Save data to storage. Returns the full path/URL."""
        pass


class S3Storage(StorageAdapter):
    """AWS S3 storage."""

    def __init__(self, bucket: str, prefix: str = ""):
        self.bucket = bucket
        self.prefix = prefix.strip("/")
        self._client = None

    @property
    def client(self):
        if self._client is None:
            try:
                import boto3
                self._client = boto3.client("s3")
            except ImportError:
                raise ImportError("boto3 required for S3 storage: pip install boto3")
        return self._client

    def _key(self, filename: str) -> str:
        if self.prefix:
            return f"{self.prefix}/{filename}"
        return filename

    def save(self, filename: str, data: bytes) -> str:
        key = self._key(filename)
        self.client.put_object(
            Bucket=self.bucket,
            Key=key,
            Body=data,
            ServerSideEncryption="AES256",
        )
        return f"s3://{self.bucket}/{key}"


def get_storage(storage_type: str = "s3", **kwargs) -> StorageAdapter:
    """
    Factory function to get storage adapter.

    Args:
        storage_type: "s3"
        **kwargs: Additional arguments for the storage adapter
            - s3: bucket (required), prefix (optional)

    Returns:
        StorageAdapter instance
    """
    if storage_type == "s3":
        bucket = kwargs.get("bucket")
        if not bucket:
            bucket = os.environ.get("DISTILLER_S3_BUCKET")
        if not bucket:
            raise ValueError("S3 bucket required: --s3-bucket or DISTILLER_S3_BUCKET env var")
        return S3Storage(bucket, kwargs.get("prefix", ""))
    else:
        raise ValueError(f"Unknown storage type: {storage_type}")
