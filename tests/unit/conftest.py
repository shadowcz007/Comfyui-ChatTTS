"""
Local conftest for unit tests.
"""

import os
import sys
import tempfile
from pathlib import Path
from typing import Generator
import pytest
from unittest.mock import MagicMock, patch

# Add the tests directory to sys.path to import mock modules
sys.path.insert(0, str(Path(__file__).parent.parent))

# Import and setup mock modules before any project imports
from mock_modules import *  # noqa: F401, F403


@pytest.fixture
def temp_dir() -> Generator[Path, None, None]:
    """Create a temporary directory for tests."""
    with tempfile.TemporaryDirectory() as tmpdir:
        yield Path(tmpdir)


@pytest.fixture
def temp_file(temp_dir: Path) -> Generator[Path, None, None]:
    """Create a temporary file in the temp directory."""
    temp_file_path = temp_dir / "test_file.txt"
    temp_file_path.write_text("test content")
    yield temp_file_path


@pytest.fixture
def mock_config():
    """Mock configuration object."""
    config = MagicMock()
    config.model_path = "/mock/model/path"
    config.device = "cpu"
    config.sample_rate = 24000
    config.temperature = 0.3
    config.top_p = 0.7
    config.top_k = 20
    return config


@pytest.fixture
def mock_audio_data():
    """Mock audio data for testing."""
    return {
        "wav": [0.1, -0.2, 0.3, -0.4, 0.5] * 1000,  # Mock audio samples
        "sample_rate": 24000,
        "duration": 2.083  # seconds
    }