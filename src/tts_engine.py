"""Text-to-speech engine wrapper (integrated with voice_cloner.py but kept separate for modularity)"""

import os
from typing import Optional, Dict, List
import numpy as np
import soundfile as sf

from src.utils import logger


class TTSEngine:
    """
    Text-to-Speech Engine
    This is a wrapper/alternative to voice_cloner for standard TTS without cloning.
    """

    def __init__(self, config: dict):
        self.config = config
        self.tts_config = config.get('tts', {})
        self.sample_rate = self.tts_config.get('sample_rate', 24000)
        self.model = None

    def load_model(self, model_name: str = 'tts_models/en/ljspeech/tacotron2-DDC'):
        """Load a standard TTS model (non-cloning)."""
        try:
            from TTS.api import TTS
            logger.info(f"Loading TTS model: {model_name}")
            self.model = TTS(model_name=model_name)
            logger.info("TTS model loaded successfully")
        except Exception as e:
            logger.error(f"Failed to load TTS model: {e}")
            raise

    def synthesize(
        self,
        text: str,
        output_path: Optional[str] = None,
        speaker: Optional[str] = None
    ) -> str:
        """
        Synthesize speech from text.
        
        Args:
            text: Text to synthesize
            output_path: Where to save the audio
            speaker: Speaker ID for multi-speaker models
            
        Returns:
            Path to generated audio file
        """
        if self.model is None:
            self.load_model()

        if output_path is None:
            import tempfile
            output_path = tempfile.mktemp(suffix='.wav')

        logger.info(f"Synthesizing: {text[:50]}...")

        try:
            self.model.tts_to_file(
                text=text,
                file_path=output_path,
                speaker=speaker
            )
            logger.info(f"Synthesis complete: {output_path}")
            return output_path

        except Exception as e:
            logger.error(f"Synthesis failed: {e}")
            raise

    def get_available_speakers(self) -> List[str]:
        """Get list of available speakers for multi-speaker models."""
        if self.model and hasattr(self.model, 'speakers'):
            return self.model.speakers
        return []

    def cleanup(self):
        """Clean up resources."""
        if self.model is not None:
            del self.model
            self.model = None
            logger.info("TTS engine resources released")