"""ClickHouse client loader. Credentials come strictly from .env + CH_CREDENTIALS_FILE."""
from __future__ import annotations

import os
from pathlib import Path
from urllib.parse import urlparse

import clickhouse_connect

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = Path(os.environ.get("STATARB_DATA_DIR") or ROOT / "data").expanduser().resolve()


def _load_kv(path: Path, *, overwrite: bool = False) -> None:
    if not path.exists():
        return
    for raw in path.read_text().splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k = k.strip()
        v = v.strip()
        k = {"username": "CH_USER", "user": "CH_USER", "password": "CH_PASSWORD"}.get(k, k)
        if overwrite or k not in os.environ:
            os.environ[k] = v


def load_env() -> None:
    _load_kv(ROOT / ".env", overwrite=False)
    cred_file = os.environ.get("CH_CREDENTIALS_FILE", "").strip()
    if cred_file:
        _load_kv(Path(cred_file).expanduser(), overwrite=False)


def get_client(timeout: int = 300):
    load_env()
    url = os.environ.get("CH_URL", "").strip()
    if not url:
        raise RuntimeError("CH_URL is not configured in .env")
    u = urlparse(url)
    if u.scheme not in ("http", "https") or not u.hostname:
        raise ValueError(f"Invalid CH_URL: {url!r}")
    secure = u.scheme == "https"
    host = u.hostname
    port = u.port or (443 if secure else 8123)
    user = os.environ.get("CH_USER", "")
    password = os.environ.get("CH_PASSWORD", "")
    database = os.environ.get("CH_DATABASE", "binance")
    if not user or not password:
        raise RuntimeError("CH_USER / CH_PASSWORD missing (check CH_CREDENTIALS_FILE)")
    return clickhouse_connect.get_client(
        host=host,
        port=port,
        username=user,
        password=password,
        secure=secure,
        database=database,
        send_receive_timeout=timeout,
    )
