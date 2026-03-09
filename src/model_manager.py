"""Model download and management."""

import os
from typing import List, Dict

from src.utils import logger, ensure_dir


class ModelsManager:
    """Manage AI model downloads and caching."""

    MODELS = {
        'whisper-large-v3': {
            'name': 'Whisper Large V3',
            'size': '~3.0 GB',
            'description': 'Best speech recognition model',
            'auto_download': True
        },
        'xtts-v2': {
            'name': 'XTTS V2',
            'size': '~1.8 GB',
            'description': 'Voice cloning & TTS model',
            'auto_download': True
        },
        'htdemucs': {
            'name': 'HT-Demucs',
            'size': '~80 MB',
            'description': 'Audio source separation model',
            'auto_download': True
        }
    }

    def __init__(self, models_dir: str = "models"):
        self.models_dir = ensure_dir(models_dir)

    def get_models_status(self) -> List[Dict]:
        """Get status of all required models."""
        statuses = []
        for model_id, info in self.MODELS.items():
            statuses.append({
                'id': model_id,
                'name': info['name'],
                'size': info['size'],
                'description': info['description'],
                'downloaded': self._is_model_downloaded(model_id)
            })
        return statuses

    def _is_model_downloaded(self, model_id: str) -> bool:
        """Check if a model has been downloaded."""
        model_path = os.path.join(self.models_dir, model_id)
        return os.path.exists(model_path) and os.listdir(model_path)

    def get_total_download_size(self) -> str:
        """Get total size of models to download."""
        return "~5 GB (first run only - models are cached)"