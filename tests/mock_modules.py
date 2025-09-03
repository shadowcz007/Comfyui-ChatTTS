"""
Mock modules for ComfyUI dependencies used in testing.
"""

import sys
from unittest.mock import MagicMock

# Create mock modules
folder_paths = MagicMock()
folder_paths.get_output_directory = MagicMock(return_value="/tmp/output")
folder_paths.get_temp_directory = MagicMock(return_value="/tmp/temp")
folder_paths.get_input_directory = MagicMock(return_value="/tmp/input")

comfy_module = MagicMock()
comfy_model_management = MagicMock()
comfy_model_management.get_torch_device = MagicMock(return_value="cpu")

# Install the mocks
sys.modules['folder_paths'] = folder_paths
sys.modules['comfy'] = comfy_module
sys.modules['comfy.model_management'] = comfy_model_management