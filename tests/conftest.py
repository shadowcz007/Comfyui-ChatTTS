"""
Shared pytest fixtures for the testing suite.
"""

import os
import sys
import tempfile
from pathlib import Path
from typing import Generator
import pytest
from unittest.mock import MagicMock, patch

# Mock ComfyUI dependencies before they're imported
sys.modules['folder_paths'] = MagicMock()
sys.modules['comfy'] = MagicMock()
sys.modules['comfy.model_management'] = MagicMock()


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


@pytest.fixture
def mock_text_input():
    """Mock text input for testing."""
    return {
        "text": "Hello, this is a test sentence for TTS.",
        "language": "en",
        "speaker": "default"
    }


@pytest.fixture
def mock_model():
    """Mock model object."""
    model = MagicMock()
    model.generate = MagicMock(return_value=([0.1, -0.2, 0.3], 24000))
    model.load_model = MagicMock()
    model.is_loaded = True
    return model


@pytest.fixture
def mock_device():
    """Mock device configuration."""
    with patch('torch.cuda.is_available', return_value=False):
        yield "cpu"


@pytest.fixture
def mock_logger():
    """Mock logger for testing."""
    logger = MagicMock()
    logger.info = MagicMock()
    logger.warning = MagicMock()
    logger.error = MagicMock()
    logger.debug = MagicMock()
    return logger


@pytest.fixture
def sample_json_data():
    """Sample JSON data for testing."""
    return {
        "config": {
            "model_name": "ChatTTS",
            "version": "1.0",
            "settings": {
                "temperature": 0.3,
                "top_p": 0.7,
                "max_length": 1000
            }
        },
        "metadata": {
            "created": "2024-01-01",
            "author": "test"
        }
    }


@pytest.fixture
def mock_file_system(temp_dir: Path):
    """Mock file system with common test files."""
    # Create mock model files
    model_dir = temp_dir / "models"
    model_dir.mkdir()
    (model_dir / "model.pt").write_text("mock model data")
    (model_dir / "config.json").write_text('{"model_type": "ChatTTS"}')
    
    # Create mock audio files
    audio_dir = temp_dir / "audio"
    audio_dir.mkdir()
    (audio_dir / "sample.wav").write_bytes(b"RIFF\x00\x00\x00\x00WAVEfmt ")
    
    # Create mock output directory
    output_dir = temp_dir / "output"
    output_dir.mkdir()
    
    return {
        "base": temp_dir,
        "models": model_dir,
        "audio": audio_dir,
        "output": output_dir
    }


@pytest.fixture(autouse=True)
def reset_environment():
    """Reset environment variables before each test."""
    # Store original values
    original_env = dict(os.environ)
    
    # Set test defaults
    os.environ.setdefault('PYTEST_RUNNING', '1')
    
    yield
    
    # Restore original environment
    os.environ.clear()
    os.environ.update(original_env)


@pytest.fixture
def mock_torch_device():
    """Mock torch device selection."""
    with patch('torch.cuda.is_available', return_value=False), \
         patch('torch.device', return_value="cpu"):
        yield


@pytest.fixture
def capture_logs(caplog):
    """Fixture to capture and provide logs for testing."""
    return caplog