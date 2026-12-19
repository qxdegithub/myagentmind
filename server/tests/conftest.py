from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

import pytest


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ["AI_DEMO_MODE"] = "true"
os.environ["DATA_DIR"] = tempfile.mkdtemp(prefix="workmind-pytest-")
os.environ["RATE_LIMIT_PER_MINUTE"] = "10000"
os.environ["LOG_LEVEL"] = "WARNING"

from fastapi.testclient import TestClient  # noqa: E402

from app.main import app  # noqa: E402


@pytest.fixture(scope="session")
def client():
    with TestClient(app) as test_client:
        yield test_client
