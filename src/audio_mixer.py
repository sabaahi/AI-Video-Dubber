"""Audio mixing and mastering module."""

import os
import subprocess
from typing import List, Dict, Optional

import numpy as np
import soundfile as sf

from src.utils import logger, ensure_dir


class AudioMixer:
    """Mix dubbed voice audio with original background audio."""

    def __init__(self, config: dict):
        self.config = config
        mix_config = config.get('audio_mixing', {})
        self.background_volume = mix_config.get('background_volume', 0.8)
        self.voice_volume = mix_config.get('voice_volume', 1.0)
        self.normalize = mix_config.get('normalize', True)
        self.target_loudness = mix_config.get('target_loudness', -16.0)
        self.crossfade_ms = mix_config.get('crossfade_ms', 50)
        self.temp_dir = ensure_dir(
            config.get('general', {}).get('temp_dir', 'temp')
        )

    def create_dubbed_track(
        self,
        segments: List[Dict],
        total_duration: float,
        sample_rate: int = 24000
    ) -> str:
        """
        Assemble all dubbed segments into a single audio track.
        DOES NOT truncate - allows natural speech to complete.
        """
        logger.info("Assembling dubbed audio track...")
        print(f"[DEBUG] Creating dubbed track: {len(segments)} segments, {total_duration:.2f}s total")

        # Create a silent track of the full duration (with extra buffer)
        buffer_seconds = 5  # Extra buffer at the end
        total_samples = int((total_duration + buffer_seconds) * sample_rate)
        dubbed_track = np.zeros(total_samples, dtype=np.float32)

        crossfade_samples = int(self.crossfade_ms * sample_rate / 1000)

        # Sort segments by start time
        sorted_segments = sorted(segments, key=lambda s: s['start'])

        for i, seg in enumerate(sorted_segments):
            audio_path = seg.get('dubbed_audio_path')
            if audio_path is None or not os.path.exists(audio_path):
                logger.warning(f"Missing dubbed audio for segment: {seg.get('text', '')[:30]}")
                continue

            # Load segment audio
            try:
                seg_audio, seg_sr = sf.read(audio_path, dtype='float32')
            except Exception as e:
                logger.warning(f"Could not read audio file {audio_path}: {e}")
                continue

            # Resample if necessary
            if seg_sr != sample_rate:
                try:
                    import librosa
                    seg_audio = librosa.resample(
                        seg_audio.astype(np.float64), 
                        orig_sr=seg_sr, 
                        target_sr=sample_rate
                    ).astype(np.float32)
                except Exception as e:
                    logger.warning(f"Could not resample segment {i}: {e}")

            # Ensure mono
            if seg_audio.ndim > 1:
                seg_audio = np.mean(seg_audio, axis=1)

            # Calculate position
            start_time = seg['start']
            start_sample = int(start_time * sample_rate)

            # Apply fade in/out
            seg_audio = self._apply_envelope(seg_audio, crossfade_samples)

            # Extend track if needed
            end_sample = start_sample + len(seg_audio)
            if end_sample > len(dubbed_track):
                extension = end_sample - len(dubbed_track) + sample_rate  # +1s buffer
                dubbed_track = np.pad(dubbed_track, (0, extension))

            # Mix into track (additive mixing with volume control)
            dubbed_track[start_sample:start_sample + len(seg_audio)] += (
                seg_audio * self.voice_volume
            )

            print(f"[DEBUG] Placed segment {i}: {start_time:.2f}s, duration: {len(seg_audio)/sample_rate:.2f}s")

        # Trim to actual content (remove excessive silence at end)
        # Find last non-silent sample
        threshold = 0.01
        non_silent = np.where(np.abs(dubbed_track) > threshold)[0]
        if len(non_silent) > 0:
            last_sound = non_silent[-1]
            # Keep 1 second after last sound
            trim_point = min(last_sound + sample_rate, len(dubbed_track))
            dubbed_track = dubbed_track[:trim_point]

        # Prevent clipping
        max_val = np.max(np.abs(dubbed_track))
        if max_val > 0.95:
            dubbed_track = dubbed_track * (0.95 / max_val)

        # Save
        output_path = os.path.join(self.temp_dir, "dubbed_voice_track.wav")
        sf.write(output_path, dubbed_track, sample_rate)

        logger.info(f"Dubbed voice track created: {output_path}")
        print(f"[DEBUG] ✓ Dubbed voice track saved")
        return output_path

    def mix_with_background(
        self,
        voice_track_path: str,
        background_path: str,
        output_path: Optional[str] = None
    ) -> str:
        """
        Mix dubbed voice track with original background audio.
        """
        logger.info("Mixing voice with background audio...")
        print("[DEBUG] Mixing voice with background...")

        if output_path is None:
            output_path = os.path.join(self.temp_dir, "mixed_audio.wav")

        # Load both tracks
        voice, voice_sr = sf.read(voice_track_path, dtype='float32')
        background, bg_sr = sf.read(background_path, dtype='float32')

        # Ensure same sample rate
        target_sr = max(voice_sr, bg_sr)

        if voice_sr != target_sr:
            try:
                import librosa
                voice = librosa.resample(
                    voice.astype(np.float64), 
                    orig_sr=voice_sr, 
                    target_sr=target_sr
                ).astype(np.float32)
            except Exception as e:
                logger.warning(f"Voice resample failed: {e}")

        if bg_sr != target_sr:
            try:
                import librosa
                background = librosa.resample(
                    background.astype(np.float64), 
                    orig_sr=bg_sr, 
                    target_sr=target_sr
                ).astype(np.float32)
            except Exception as e:
                logger.warning(f"Background resample failed: {e}")

        # Ensure mono for voice
        if voice.ndim > 1:
            voice = np.mean(voice, axis=1)

        # Handle background (could be stereo)
        if background.ndim > 1:
            background_mono = np.mean(background, axis=1)
        else:
            background_mono = background

        # Match lengths
        max_len = max(len(voice), len(background_mono))
        if len(voice) < max_len:
            voice = np.pad(voice, (0, max_len - len(voice)))
        if len(background_mono) < max_len:
            background_mono = np.pad(background_mono, (0, max_len - len(background_mono)))

        # Apply volume adjustments
        voice = voice * self.voice_volume
        background_mono = background_mono * self.background_volume

        # Duck the background when voice is present
        background_ducked = self._duck_background(voice, background_mono, target_sr)

        # Mix
        mixed = voice + background_ducked

        # Normalize
        if self.normalize:
            mixed = self._normalize_loudness(mixed, target_sr)

        # Prevent clipping
        max_val = np.max(np.abs(mixed))
        if max_val > 0.95:
            mixed = mixed * (0.95 / max_val)

        sf.write(output_path, mixed, target_sr)
        logger.info(f"Mixed audio saved: {output_path}")
        print(f"[DEBUG] ✓ Mixed audio saved: {output_path}")

        return output_path

    def _duck_background(
        self,
        voice: np.ndarray,
        background: np.ndarray,
        sample_rate: int,
        duck_amount: float = 0.6,  # Increased ducking
        attack_ms: float = 30,      # Faster attack
        release_ms: float = 150     # Faster release
    ) -> np.ndarray:
        """
        Duck (reduce volume of) background audio when voice is present.
        Creates a more professional sounding mix.
        """
        # Compute voice energy envelope
        frame_size = int(sample_rate * 0.02)  # 20ms frames
        hop_size = frame_size // 2

        # RMS energy of voice
        n_frames = len(voice) // hop_size
        envelope = np.zeros(len(voice))

        for i in range(n_frames):
            start = i * hop_size
            end = min(start + frame_size, len(voice))
            frame = voice[start:end]
            rms = np.sqrt(np.mean(frame ** 2))
            envelope[start:end] = np.maximum(envelope[start:end], rms)

        # Smooth the envelope
        attack_samples = int(attack_ms * sample_rate / 1000)
        release_samples = int(release_ms * sample_rate / 1000)

        smoothed = np.zeros_like(envelope)
        current = 0.0

        for i in range(len(envelope)):
            if envelope[i] > current:
                # Attack
                alpha = 1.0 - np.exp(-1.0 / max(attack_samples, 1))
                current = alpha * envelope[i] + (1 - alpha) * current
            else:
                # Release
                alpha = 1.0 - np.exp(-1.0 / max(release_samples, 1))
                current = alpha * envelope[i] + (1 - alpha) * current
            smoothed[i] = current

        # Normalize envelope to 0-1 range
        max_env = np.max(smoothed)
        if max_env > 0:
            smoothed = smoothed / max_env

        # Create ducking gain
        # Where voice is loud, reduce background
        threshold = 0.05  # Lower threshold for more ducking
        ducking_gain = np.where(
            smoothed > threshold,
            1.0 - duck_amount * (smoothed - threshold) / (1.0 - threshold),
            1.0
        )
        
        # Ensure minimum gain
        ducking_gain = np.clip(ducking_gain, 0.2, 1.0)

        return background * ducking_gain

    def _normalize_loudness(
        self, audio: np.ndarray, sample_rate: int
    ) -> np.ndarray:
        """Normalize audio to target loudness in LUFS."""
        try:
            import pyloudnorm as pyln

            meter = pyln.Meter(sample_rate)
            loudness = meter.integrated_loudness(audio)

            if np.isinf(loudness) or np.isnan(loudness):
                return audio

            audio_normalized = pyln.normalize.loudness(
                audio, loudness, self.target_loudness
            )
            return audio_normalized

        except ImportError:
            logger.warning("pyloudnorm not available, using peak normalization")
            peak = np.max(np.abs(audio))
            if peak > 0:
                return audio * (0.9 / peak)
            return audio

    def _apply_envelope(
        self, audio: np.ndarray, fade_samples: int
    ) -> np.ndarray:
        """Apply fade in/out envelope to audio segment."""
        if len(audio) < fade_samples * 2:
            fade_samples = len(audio) // 4
        
        if fade_samples < 10:
            return audio

        audio = audio.copy()  # Don't modify original

        # Fade in
        fade_in = np.linspace(0, 1, fade_samples)
        audio[:fade_samples] *= fade_in

        # Fade out
        fade_out = np.linspace(1, 0, fade_samples)
        audio[-fade_samples:] *= fade_out

        return audio

    def enhance_voice(self, audio_path: str) -> str:
        """Apply voice enhancement (de-noise, EQ, compression)."""
        try:
            import noisereduce as nr

            audio, sr = sf.read(audio_path, dtype='float32')

            # Noise reduction
            audio_denoised = nr.reduce_noise(
                y=audio, sr=sr,
                prop_decrease=0.6,
                stationary=False
            )

            sf.write(audio_path, audio_denoised, sr)
            logger.info("Voice enhancement applied")

        except ImportError:
            logger.warning("noisereduce not available, skipping voice enhancement")

        return audio_path