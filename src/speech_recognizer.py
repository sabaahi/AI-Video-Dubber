"""Speech recognition with speaker diarization using Faster-Whisper."""

import os
from typing import List, Dict, Any, Optional

from src.utils import logger, get_device, get_compute_type


class SpeechRecognizer:
    """Transcribe speech with timestamps and speaker detection."""

    def __init__(self, config: dict):
        self.config = config
        sr_config = config.get('speech_recognition', {})
        self.model_name = sr_config.get('model', 'large-v3')
        self.beam_size = sr_config.get('beam_size', 5)
        self.word_timestamps = sr_config.get('word_timestamps', True)
        self.vad_filter = sr_config.get('vad_filter', True)
        self.language = sr_config.get('language', 'auto')

        # Force GPU for large models
        device_config = sr_config.get('device', 'auto')
        if device_config == 'auto':
            self.device = get_device()
        else:
            self.device = device_config

        self.compute_type = sr_config.get('compute_type', get_compute_type(self.device))
        self.model = None

    def load_model(self):
        """Load the Faster-Whisper model (GPU-optimized)."""
        if self.model is not None:
            return

        logger.info(f"Loading Whisper model: {self.model_name} on {self.device}")
        print(f"[DEBUG] Loading Whisper Large-v3 on {self.device}...")

        # GPU optimizations
        import os
        if self.device == 'cuda':
            os.environ['CUDA_LAUNCH_BLOCKING'] = '0'
            os.environ['OMP_NUM_THREADS'] = '4'
        else:
            os.environ['OMP_NUM_THREADS'] = '1'

        try:
            from faster_whisper import WhisperModel

            print(f"[DEBUG] Device: {self.device}, Compute type: {self.compute_type}")
            
            self.model = WhisperModel(
                self.model_name,
                device=self.device,
                compute_type=self.compute_type,
                download_root=os.path.join(
                    self.config.get('general', {}).get('models_dir', 'models'),
                    'whisper'
                ),
                num_workers=4 if self.device == 'cuda' else 1,
                cpu_threads=8 if self.device == 'cuda' else 1
            )
            
            logger.info(f"Whisper {self.model_name} loaded successfully on {self.device}")
            print(f"[DEBUG] ✓ Whisper {self.model_name} loaded on {self.device}!")

        except Exception as e:
            logger.error(f"Failed to load Faster-Whisper: {e}")
            print(f"[DEBUG] ✗ Faster-Whisper failed, trying standard Whisper: {e}")
            self._load_standard_whisper()

    def _load_standard_whisper(self):
        """Fallback to standard OpenAI Whisper."""
        import whisper
        
        print(f"[DEBUG] Loading standard Whisper {self.model_name}...")
        
        self.model = whisper.load_model(
            self.model_name, 
            device=self.device,
            download_root=os.path.join(
                self.config.get('general', {}).get('models_dir', 'models'),
                'whisper'
            )
        )
        self._use_standard = True
        logger.info(f"Standard Whisper {self.model_name} loaded on {self.device}")
        print(f"[DEBUG] ✓ Standard Whisper loaded on {self.device}")

    def transcribe(
        self,
        audio_path: str,
        language: Optional[str] = None
    ) -> Dict[str, Any]:
        """Transcribe audio file with word-level timestamps."""
        self.load_model()

        lang = language if language and language != 'auto' else None

        if hasattr(self, '_use_standard') and self._use_standard:
            return self._transcribe_standard(audio_path, lang)

        logger.info(f"Transcribing: {audio_path}")
        print(f"[DEBUG] Transcribing with Faster-Whisper on {self.device}...")

        segments_gen, info = self.model.transcribe(
            audio_path,
            language=lang,
            beam_size=self.beam_size,
            word_timestamps=self.word_timestamps,
            vad_filter=self.vad_filter,
            vad_parameters=dict(
                min_silence_duration_ms=500,
                speech_pad_ms=200
            )
        )

        detected_language = info.language
        logger.info(f"Detected language: {detected_language} (probability: {info.language_probability:.2f})")

        segments = []
        for segment in segments_gen:
            seg_dict = {
                'start': segment.start,
                'end': segment.end,
                'text': segment.text.strip(),
                'words': [],
                'speaker': 'SPEAKER_00'
            }

            if segment.words:
                for word in segment.words:
                    seg_dict['words'].append({
                        'start': word.start,
                        'end': word.end,
                        'word': word.word,
                        'probability': word.probability
                    })

            segments.append(seg_dict)

        result = {
            'language': detected_language,
            'segments': segments,
            'full_text': ' '.join([s['text'] for s in segments])
        }

        logger.info(f"Transcription complete: {len(segments)} segments")
        print(f"[DEBUG] ✓ Transcription done: {len(segments)} segments")

        return result

    def _transcribe_standard(self, audio_path: str, language: Optional[str]) -> Dict[str, Any]:
        """Transcribe using standard Whisper."""
        import torch
        
        print(f"[DEBUG] Using standard Whisper on {self.device}...")
        
        with torch.no_grad():
            result = self.model.transcribe(
                audio_path,
                language=language,
                word_timestamps=True,
                verbose=False,
                fp16=(self.device == 'cuda')  # Use FP16 on GPU
            )

        segments = []
        for segment in result['segments']:
            seg_dict = {
                'start': segment['start'],
                'end': segment['end'],
                'text': segment['text'].strip(),
                'words': [],
                'speaker': 'SPEAKER_00'
            }

            if 'words' in segment:
                for word in segment['words']:
                    seg_dict['words'].append({
                        'start': word['start'],
                        'end': word['end'],
                        'word': word['word'],
                        'probability': word.get('probability', 1.0)
                    })

            segments.append(seg_dict)

        return {
            'language': result.get('language', 'unknown'),
            'segments': segments,
            'full_text': result.get('text', '')
        }

    def detect_speakers(self, audio_path: str, segments: list) -> list:
        """Simple speaker diarization."""
        logger.info("Performing speaker detection...")
        print("[DEBUG] Starting speaker detection...")

        try:
            import librosa
            import numpy as np
            from scipy.spatial.distance import cosine

            y, sr = librosa.load(audio_path, sr=16000)

            embeddings = []
            for seg in segments:
                start_sample = int(seg['start'] * sr)
                end_sample = int(seg['end'] * sr)
                chunk = y[start_sample:end_sample]

                if len(chunk) < sr * 0.1:
                    embeddings.append(None)
                    continue

                mfcc = librosa.feature.mfcc(y=chunk, sr=sr, n_mfcc=20)
                embedding = np.mean(mfcc, axis=1)
                embeddings.append(embedding)

            speaker_centroids = []

            if embeddings and embeddings[0] is not None:
                speaker_centroids.append(embeddings[0])

            for i, emb in enumerate(embeddings):
                if emb is None:
                    segments[i]['speaker'] = 'SPEAKER_00'
                    continue

                assigned = False
                for j, centroid in enumerate(speaker_centroids):
                    similarity = 1 - cosine(emb, centroid)
                    if similarity > 0.85:
                        segments[i]['speaker'] = f'SPEAKER_{j:02d}'
                        speaker_centroids[j] = (speaker_centroids[j] + emb) / 2
                        assigned = True
                        break

                if not assigned:
                    new_speaker = f'SPEAKER_{len(speaker_centroids):02d}'
                    segments[i]['speaker'] = new_speaker
                    speaker_centroids.append(emb)

            unique_speakers = set(s['speaker'] for s in segments)
            logger.info(f"Detected {len(unique_speakers)} speaker(s): {unique_speakers}")
            print(f"[DEBUG] Detected {len(unique_speakers)} speaker(s)")

        except Exception as e:
            logger.warning(f"Speaker detection failed: {e}")
            print(f"[DEBUG] Speaker detection failed: {e}")
            for seg in segments:
                seg['speaker'] = 'SPEAKER_00'

        return segments