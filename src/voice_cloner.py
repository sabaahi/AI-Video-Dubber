"""Voice cloning using Coqui XTTS v2 - the best open-source voice cloning model."""

import os
import tempfile
from typing import Optional, Dict

import numpy as np
import soundfile as sf
import torch

from src.utils import logger, ensure_dir, get_device


class VoiceCloner:
    """
    Clone voices using Coqui XTTS v2.
    
    XTTS v2 is the state-of-the-art open-source voice cloning model that:
    - Clones any voice from just 6+ seconds of reference audio
    - Supports 17+ languages
    - Produces natural, human-like speech
    - Preserves emotion and speaking style
    """

    SUPPORTED_LANGUAGES = [
        'en', 'es', 'fr', 'de', 'it', 'pt', 'pl', 'tr', 'ru',
        'nl', 'cs', 'ar', 'zh', 'ja', 'ko', 'hu', 'hi'
    ]

    def __init__(self, config: dict):
        """Initialize the voice cloner."""
        self.config = config
        self.models_dir = ensure_dir(
            config.get('general', {}).get('models_dir', 'models')
        )
        self.temp_dir = ensure_dir(
            config.get('general', {}).get('temp_dir', 'temp')
        )

        vc_config = config.get('voice_cloning', {})
        self.model_name = vc_config.get(
            'model', 'tts_models/multilingual/multi-dataset/xtts_v2'
        )

        tts_config = config.get('tts', {})
        self.temperature = tts_config.get('temperature', 0.65)
        self.repetition_penalty = tts_config.get('repetition_penalty', 5.0)
        self.top_k = tts_config.get('top_k', 50)
        self.top_p = tts_config.get('top_p', 0.85)

        self.device = get_device()
        self.model = None
        self._speaker_embeddings = {}

    def load_model(self):
        """Load the XTTS v2 model."""
        if self.model is not None:
            return

        # Set environment variables for stability
        os.environ['OMP_NUM_THREADS'] = '1'
        os.environ['MKL_NUM_THREADS'] = '1'
        os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

        logger.info(f"Loading voice cloning model: XTTS v2")
        logger.info(f"Device: {self.device}")
        print(f"[DEBUG] Loading XTTS v2 model on {self.device}...")

        try:
            from TTS.api import TTS

            # Force CPU mode for stability
            use_gpu = (self.device == 'cuda')
            
            print(f"[DEBUG] Initializing TTS (gpu={use_gpu})...")
            
            self.model = TTS(
                model_name=self.model_name,
                progress_bar=True,
                gpu=use_gpu
            )

            logger.info("XTTS v2 model loaded successfully")
            print("[DEBUG] ✓ XTTS v2 model loaded successfully!")

        except Exception as e:
            logger.error(f"Failed to load XTTS v2: {e}")
            print(f"[DEBUG] ✗ Failed to load XTTS v2: {e}")
            import traceback
            traceback.print_exc()
            raise

    def clone_and_speak(
        self,
        text: str,
        reference_audio_path: str,
        language: str = 'en',
        output_path: Optional[str] = None,
        speed: float = 1.0
    ) -> str:
        """
        Generate speech in a cloned voice.

        Args:
            text: Text to speak
            reference_audio_path: Path to reference audio for voice cloning
            language: Target language code
            output_path: Where to save the output
            speed: Speech speed multiplier

        Returns:
            Path to generated audio file
        """
        self.load_model()

        if output_path is None:
            output_path = os.path.join(self.temp_dir, "cloned_speech.wav")

        # Map language codes to XTTS supported codes
        lang = self._map_language(language)

        logger.debug(f"Generating cloned speech: '{text[:50]}...' in {lang}")
        print(f"[DEBUG] Generating speech for: '{text[:30]}...'")

        try:
            # Use XTTS v2's tts_to_file method with speaker reference
            self.model.tts_to_file(
                text=text,
                file_path=output_path,
                speaker_wav=reference_audio_path,
                language=lang,
                split_sentences=True
            )

            # Apply speed adjustment if needed (with safe fallback)
            if speed != 1.0:
                output_path = self._adjust_speed_safe(output_path, speed)

            return output_path

        except Exception as e:
            logger.error(f"Voice cloning failed: {e}")
            print(f"[DEBUG] ✗ Voice cloning failed: {e}")
            raise

    def clone_and_speak_advanced(
        self,
        text: str,
        reference_audio_path: str,
        language: str = 'en',
        output_path: Optional[str] = None,
        speed: float = 1.0,
        emotion: Optional[str] = None
    ) -> str:
        """
        Advanced voice cloning with more control over generation parameters.
        Uses the lower-level XTTS API for finer control.
        """
        self.load_model()

        if output_path is None:
            output_path = os.path.join(self.temp_dir, "cloned_speech_adv.wav")

        lang = self._map_language(language)

        try:
            # Access the synthesizer directly for more control
            synthesizer = self.model.synthesizer

            if hasattr(synthesizer, 'tts_model') and hasattr(synthesizer.tts_model, 'synthesize'):
                # Direct XTTS API access
                tts_model = synthesizer.tts_model

                # Compute speaker latents from reference audio
                gpt_cond_latent, speaker_embedding = tts_model.get_conditioning_latents(
                    audio_path=[reference_audio_path]
                )

                # Cache the embeddings
                self._speaker_embeddings[reference_audio_path] = {
                    'gpt_cond_latent': gpt_cond_latent,
                    'speaker_embedding': speaker_embedding
                }

                # Generate speech with fine-tuned parameters
                out = tts_model.inference(
                    text=text,
                    language=lang,
                    gpt_cond_latent=gpt_cond_latent,
                    speaker_embedding=speaker_embedding,
                    temperature=self.temperature,
                    repetition_penalty=self.repetition_penalty,
                    top_k=self.top_k,
                    top_p=self.top_p,
                    speed=speed,
                    enable_text_splitting=True
                )

                # Save output
                wav = torch.tensor(out["wav"]).unsqueeze(0)
                import torchaudio
                torchaudio.save(output_path, wav, 24000)

            else:
                # Fallback to standard API
                return self.clone_and_speak(
                    text, reference_audio_path, language, output_path, speed
                )

            return output_path

        except Exception as e:
            logger.warning(f"Advanced cloning failed, using standard method: {e}")
            return self.clone_and_speak(
                text, reference_audio_path, language, output_path, speed
            )

    def generate_segment_audio(
        self,
        segment: Dict,
        reference_audio_path: str,
        target_language: str,
        output_dir: str,
        segment_index: int
    ) -> Dict:
        """
        Generate dubbed audio for a single segment.
        Generates complete speech without truncation.
        """
        text = segment.get('translated_text', segment.get('text', ''))
        original_duration = segment['end'] - segment['start']

        output_path = os.path.join(output_dir, f"segment_{segment_index:04d}.wav")

        print(f"[DEBUG] Generating segment {segment_index}: '{text[:50]}...'")

        # Generate speech at normal speed - let it complete naturally
        self.clone_and_speak(
            text=text,
            reference_audio_path=reference_audio_path,
            language=target_language,
            output_path=output_path,
            speed=1.0
        )

        # Read generated audio duration
        try:
            generated_audio, sr = sf.read(output_path)
            generated_duration = len(generated_audio) / sr
        except Exception as e:
            logger.warning(f"Could not read generated audio: {e}")
            generated_duration = original_duration

        # Log timing info
        time_diff = generated_duration - original_duration
        if abs(time_diff) > 0.5:
            print(f"[DEBUG] Segment {segment_index}: generated {generated_duration:.2f}s vs original {original_duration:.2f}s (diff: {time_diff:+.2f}s)")
        
        segment['dubbed_audio_path'] = output_path
        segment['dubbed_duration'] = generated_duration

        print(f"[DEBUG] ✓ Segment {segment_index} complete")

        return segment

    def _adjust_speed_safe(self, audio_path: str, speed: float) -> str:
        """
        Adjust audio speed with multiple fallback methods.
        This handles NumPy/librosa compatibility issues.
        """
        if speed == 1.0:
            return audio_path
        
        print(f"[DEBUG] Adjusting speed by {speed:.2f}x...")

        # Method 1: Try librosa with float64 conversion (fixes numpy dtype issue)
        try:
            return self._adjust_speed_librosa(audio_path, speed)
        except Exception as e:
            logger.warning(f"Librosa speed adjustment failed: {e}")
            print(f"[DEBUG] Librosa method failed: {e}")

        # Method 2: Try scipy-based resampling
        try:
            return self._adjust_speed_scipy(audio_path, speed)
        except Exception as e:
            logger.warning(f"Scipy speed adjustment failed: {e}")
            print(f"[DEBUG] Scipy method failed: {e}")

        # Method 3: Try simple resampling
        try:
            return self._adjust_speed_simple(audio_path, speed)
        except Exception as e:
            logger.warning(f"Simple speed adjustment failed: {e}")
            print(f"[DEBUG] Simple method failed: {e}")

        # All methods failed, return original
        logger.warning(f"All speed adjustment methods failed, using original audio")
        print(f"[DEBUG] All speed methods failed, keeping original")
        return audio_path

    def _adjust_speed_librosa(self, audio_path: str, speed: float) -> str:
        """Adjust speed using librosa with numpy dtype fix."""
        import librosa

        # Load audio as float64 (fixes numpy dtype issues)
        y, sr = librosa.load(audio_path, sr=None, dtype=np.float64)
        
        # Time stretch
        y_stretched = librosa.effects.time_stretch(y, rate=speed)
        
        # Convert to float32 for saving
        y_stretched = y_stretched.astype(np.float32)
        
        # Save
        sf.write(audio_path, y_stretched, sr)
        print(f"[DEBUG] ✓ Librosa speed adjustment successful")
        
        return audio_path

    def _adjust_speed_scipy(self, audio_path: str, speed: float) -> str:
        """Adjust speed using scipy resampling."""
        from scipy import signal

        # Load audio
        audio, sr = sf.read(audio_path, dtype='float32')
        
        # Calculate new length
        new_length = int(len(audio) / speed)
        
        # Resample
        if len(audio.shape) == 1:
            # Mono
            resampled = signal.resample(audio, new_length)
        else:
            # Stereo
            resampled = np.zeros((new_length, audio.shape[1]), dtype=np.float32)
            for ch in range(audio.shape[1]):
                resampled[:, ch] = signal.resample(audio[:, ch], new_length)
        
        # Save
        sf.write(audio_path, resampled.astype(np.float32), sr)
        print(f"[DEBUG] ✓ Scipy speed adjustment successful")
        
        return audio_path

    def _adjust_speed_simple(self, audio_path: str, speed: float) -> str:
        """Simple speed adjustment by resampling (changes pitch)."""
        # Load audio
        audio, sr = sf.read(audio_path, dtype='float32')
        
        # Calculate new sample rate (this changes pitch too, but it's a fallback)
        new_sr = int(sr * speed)
        
        # Save with new sample rate
        sf.write(audio_path, audio, new_sr)
        
        # Reload and save at original sample rate
        audio2, _ = sf.read(audio_path, dtype='float32')
        sf.write(audio_path, audio2, sr)
        
        print(f"[DEBUG] ✓ Simple speed adjustment successful")
        
        return audio_path

    def _map_language(self, language: str) -> str:
        """Map language code to XTTS supported language."""
        lang = language.lower()[:2]

        if lang in self.SUPPORTED_LANGUAGES:
            return lang

        # Map some common alternatives
        lang_map = {
            'cmn': 'zh', 'yue': 'zh', 'zho': 'zh',
            'por': 'pt', 'spa': 'es', 'fra': 'fr',
            'deu': 'de', 'ita': 'it', 'jpn': 'ja',
            'kor': 'ko', 'rus': 'ru', 'tur': 'tr',
            'pol': 'pl', 'nld': 'nl', 'ces': 'cs',
            'ara': 'ar', 'hun': 'hu', 'hin': 'hi'
        }

        mapped = lang_map.get(lang, 'en')
        if mapped != lang:
            logger.warning(f"Language '{language}' mapped to '{mapped}'")

        return mapped

    def cleanup(self):
        """Clean up model resources."""
        if self.model is not None:
            del self.model
            self.model = None
            self._speaker_embeddings.clear()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            logger.info("Voice cloner resources released")
            print("[DEBUG] Voice cloner resources released")