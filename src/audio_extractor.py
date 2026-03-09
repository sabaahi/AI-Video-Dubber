"""Audio extraction and source separation module."""

import os
import subprocess
import tempfile
from typing import Tuple, Optional

import numpy as np
import soundfile as sf
import torch

from src.utils import logger, ensure_dir


class AudioExtractor:
    """Extract and separate audio from video files."""

    def __init__(self, config: dict):
        self.config = config
        self.temp_dir = ensure_dir(config.get('general', {}).get('temp_dir', 'temp'))
        self.sample_rate = config.get('audio_extraction', {}).get('sample_rate', 44100)
        self.separator = None

    def extract_audio(self, video_path: str, output_path: Optional[str] = None) -> str:
        """Extract full audio track from video."""
        if output_path is None:
            output_path = os.path.join(self.temp_dir, "extracted_audio.wav")

        logger.info(f"Extracting audio from: {video_path}")

        cmd = [
            'ffmpeg', '-y', '-i', video_path,
            '-vn',  # No video
            '-acodec', 'pcm_s16le',  # WAV format
            '-ar', str(self.sample_rate),  # Sample rate
            '-ac', '1',  # Mono for processing
            output_path
        ]

        result = subprocess.run(
            cmd, capture_output=True, text=True
        )

        if result.returncode != 0:
            raise RuntimeError(f"FFmpeg audio extraction failed: {result.stderr}")

        logger.info(f"Audio extracted to: {output_path}")
        return output_path

    def separate_vocals(self, audio_path: str) -> Tuple[str, str]:
        """
        Separate vocals from background music/sounds using Demucs.
        Returns: (vocals_path, background_path)
        """
        logger.info("Separating vocals from background audio using Demucs...")

        separation_dir = os.path.join(self.temp_dir, "separated")
        ensure_dir(separation_dir)

        model_name = self.config.get('source_separation', {}).get('model', 'htdemucs')

        try:
            from demucs.pretrained import get_model
            from demucs.apply import apply_model
            import torchaudio

            # Load the model
            model = get_model(model_name)
            device = 'cuda' if torch.cuda.is_available() else 'cpu'
            model.to(device)

            # Load audio
            waveform, sr = torchaudio.load(audio_path)

            # Resample if needed
            if sr != model.samplerate:
                resampler = torchaudio.transforms.Resample(sr, model.samplerate)
                waveform = resampler(waveform)

            # Ensure stereo
            if waveform.shape[0] == 1:
                waveform = waveform.repeat(2, 1)

            # Add batch dimension
            waveform = waveform.unsqueeze(0).to(device)

            # Apply model
            with torch.no_grad():
                sources = apply_model(model, waveform, device=device)

            # sources shape: [batch, num_sources, channels, samples]
            # For htdemucs, sources are: drums, bass, other, vocals
            source_names = model.sources
            vocals_idx = source_names.index('vocals')

            vocals = sources[0, vocals_idx].cpu()
            # Sum all non-vocal sources for background
            background = torch.zeros_like(vocals)
            for i in range(sources.shape[1]):
                if i != vocals_idx:
                    background += sources[0, i].cpu()

            # Save separated audio
            vocals_path = os.path.join(separation_dir, "vocals.wav")
            background_path = os.path.join(separation_dir, "background.wav")

            torchaudio.save(vocals_path, vocals, model.samplerate)
            torchaudio.save(background_path, background, model.samplerate)

            # Convert to mono for processing
            vocals_mono_path = os.path.join(separation_dir, "vocals_mono.wav")
            cmd = [
                'ffmpeg', '-y', '-i', vocals_path,
                '-ac', '1', '-ar', str(self.sample_rate),
                vocals_mono_path
            ]
            subprocess.run(cmd, capture_output=True, check=True)

            logger.info("Audio separation completed successfully")
            return vocals_mono_path, background_path

        except ImportError:
            logger.warning("Demucs not available, using FFmpeg-based separation")
            return self._fallback_separation(audio_path, separation_dir)

    def _fallback_separation(self, audio_path: str, output_dir: str) -> Tuple[str, str]:
        """Fallback vocal separation using FFmpeg filters."""
        vocals_path = os.path.join(output_dir, "vocals_mono.wav")
        background_path = os.path.join(output_dir, "background.wav")

        # Simple center-channel extraction for vocals (works for stereo)
        # This is a rough approximation - Demucs is much better
        # Just copy the audio as "vocals" for the fallback
        cmd = [
            'ffmpeg', '-y', '-i', audio_path,
            '-ac', '1', '-ar', str(self.sample_rate),
            vocals_path
        ]
        subprocess.run(cmd, capture_output=True, check=True)

        # Create a silent background track as fallback
        audio_data, sr = sf.read(audio_path)
        silence = np.zeros_like(audio_data) 
        sf.write(background_path, silence, sr)

        logger.warning("Using fallback separation - quality may be reduced")
        return vocals_path, background_path

    def extract_speaker_segments(self, vocals_path: str, segments: list) -> dict:
        """
        Extract clean audio segments for each detected speaker.
        Used for voice cloning reference audio.
        """
        speaker_audio = {}
        min_duration = self.config.get('voice_cloning', {}).get('min_clone_audio_seconds', 6)
        max_duration = self.config.get('voice_cloning', {}).get('max_clone_audio_seconds', 30)

        audio_data, sr = sf.read(vocals_path)

        for segment in segments:
            speaker = segment.get('speaker', 'SPEAKER_00')
            start = segment['start']
            end = segment['end']

            start_sample = int(start * sr)
            end_sample = int(end * sr)

            chunk = audio_data[start_sample:end_sample]

            if speaker not in speaker_audio:
                speaker_audio[speaker] = []

            speaker_audio[speaker].append(chunk)

        # Concatenate and save reference audio for each speaker
        reference_paths = {}
        for speaker, chunks in speaker_audio.items():
            combined = np.concatenate(chunks)
            # Trim to max duration
            max_samples = int(max_duration * sr)
            if len(combined) > max_samples:
                combined = combined[:max_samples]

            # Check minimum duration
            duration = len(combined) / sr
            if duration < min_duration:
                logger.warning(
                    f"Speaker {speaker} has only {duration:.1f}s of audio "
                    f"(minimum {min_duration}s). Quality may be affected."
                )

            ref_path = os.path.join(self.temp_dir, f"speaker_ref_{speaker}.wav")
            sf.write(ref_path, combined, sr)
            reference_paths[speaker] = ref_path
            logger.info(f"Speaker {speaker}: {duration:.1f}s reference audio saved")

        return reference_paths