"""Application web locale NANNYCARE (FastAPI + WebSocket, 127.0.0.1 uniquement, zero CDN)."""
from __future__ import annotations

from .server import create_app

__all__ = ["create_app"]
