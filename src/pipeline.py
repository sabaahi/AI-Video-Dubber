"""Main dubbing pipeline - orchestrates all processing steps."""

import os
import time
import shutil
from typing import Optional, Callable, Dict, Any

from src.audio_extractor import AudioExtractor
from src.speech_recognizer import SpeechRecognizer
from src.translator import Translator
from src.voice_cloner import VoiceCloner
from src.audio_mixer import AudioMixer
from src.video_composer import VideoComposer, generate_srt_subtitles
from src.utils import (
    logger, load_config, ensure_dir, get_video_info,
    check_ffmpeg, format_time
)


class DubbingPipeline:
    """
    Complete video dubbing pipeline.

    Steps:
    1. Extract audio from video
    2. Separate vocals from background
    3. Transcribe speech with timestamps
    4. Detect speakers
    5. Translate text to target language
    6. Clone each speaker's voice
    7. Generate dubbed speech for each segment
    8. Mix dubbed audio with background
    9. Compose final video
    """

    def __init__(self, config: Optional[dict] = None):
        self.config = config or load_config()
        self.temp_dir = ensure_dir(self.config.get('general', {}).get('temp_dir', 'temp'))
        self.output_dir = ensure_dir(self.config.get('general', {}).get('output_dir', 'output'))

        # Initialize components
        self.audio_extractor = AudioExtractor(self.config)
        self.speech_recognizer = SpeechRecognizer(self.config)
        self.translator = Translator(self.config)
        self.voice_cloner = VoiceCloner(self.config)
        self.audio_mixer = AudioMixer(self.config)
        self.video_composer = VideoComposer(self.config)

        # Progress callback
        self._progress_callback: Optional[Callable] = None
        self._status_callback: Optional[Callable] = None
        self._cancelled = False

    def set_progress_callback(self, callback: Callable[[float, str], None]):
        """Set callback for progress updates: callback(progress_pct, message)"""
        self._progress_callback = callback

    def set_status_callback(self, callback: Callable[[str], None]):
        """Set callback for status updates."""
        self._status_callback = callback

    def cancel(self):
        """Cancel the current operation."""
        self._cancelled = True

    def _update_progress(self, progress: float, message: str):
        """Update progress via callback."""
        if self._progress_callback:
            self._progress_callback(progress, message)
        logger.info(f"[{progress:.0f}%] {message}")

    def _update_status(self, status: str):
        """Update status via callback."""
        if self._status_callback:
            self._status_callback(status)

    def _check_cancelled(self):
        """Check if operation was cancelled."""
        if self._cancelled:
            raise InterruptedError("Operation cancelled by user")

    def dub_video(
        self,
        video_path: str,
        target_language: str,
        source_language: Optional[str] = None,
        output_path: Optional[str] = None,
        generate_subtitles: bool = True
    ) -> str:
        """
        Main method to dub a video from one language to another.

        Args:
            video_path: Path to input video file
            target_language: Target language code (e.g., 'en', 'es', 'fr')
            source_language: Source language code (auto-detect if None)
            output_path: Where to save the dubbed video
            generate_subtitles: Whether to generate SRT subtitle file

        Returns:
            Path to the dubbed video file
        """
        start_time = time.time()
        self._cancelled = False

        # Validate inputs
        if not os.path.exists(video_path):
            raise FileNotFoundError(f"Video file not found: {video_path}")

        if not check_ffmpeg():
            raise RuntimeError(
                "FFmpeg not found! Please install FFmpeg and add it to your PATH.\n"
                "Download from: https://ffmpeg.org/download.html"
            )

        # Set up output path
        if output_path is None:
            base_name = os.path.splitext(os.path.basename(video_path))[0]
            output_path = os.path.join(
                self.output_dir,
                f"{base_name}_dubbed_{target_language}.mp4"
            )

        # Get video info
        video_info = get_video_info(video_path)
        total_duration = video_info.get('duration', 0)
        logger.info(f"Video duration: {format_time(total_duration)}")
        logger.info(f"Video: {video_info.get('video', {}).get('width', '?')}x"
                     f"{video_info.get('video', {}).get('height', '?')}")

        # Create working directory for this job
        job_dir = ensure_dir(os.path.join(self.temp_dir, "current_job"))
        segments_dir = ensure_dir(os.path.join(job_dir, "segments"))

        try:
            # ═══════════════════════════════════════════════════
            # STEP 1: Extract Audio (5%)
            # ═══════════════════════════════════════════════════
            self._check_cancelled()
            self._update_progress(2, "Extracting audio from video...")

            audio_path = self.audio_extractor.extract_audio(
                video_path,
                os.path.join(job_dir, "extracted_audio.wav")
            )

            # ═══════════════════════════════════════════════════
            # STEP 2: Separate Vocals from Background (15%)
            # ═══════════════════════════════════════════════════
            self._check_cancelled()
            self._update_progress(5, "Separating vocals from background audio...")

            vocals_path, background_path = self.audio_extractor.separate_vocals(
                audio_path
            )

            # ═══════════════════════════════════════════════════
            # STEP 3: Transcribe Speech (30%)
            # ═══════════════════════════════════════════════════
            self._check_cancelled()
            self._update_progress(15, "Transcribing speech (this may take a while)...")

            transcription = self.speech_recognizer.transcribe(
                vocals_path,
                language=source_language
            )

            detected_language = transcription['language']
            segments = transcription['segments']

            if not segments:
                raise ValueError("No speech detected in the video!")

            logger.info(f"Detected language: {detected_language}")
            logger.info(f"Transcribed {len(segments)} segments")

            # ═══════════════════════════════════════════════════
            # STEP 4: Speaker Detection (35%)
            # ═══════════════════════════════════════════════════
            self._check_cancelled()
            self._update_progress(30, "Detecting speakers...")

            if self.config.get('voice_cloning', {}).get('speaker_segments', True):
                segments = self.speech_recognizer.detect_speakers(
                    vocals_path, segments
                )

            # ═══════════════════════════════════════════════════
            # STEP 5: Translation (45%)
            # ═══════════════════════════════════════════════════
            self._check_cancelled()
            self._update_progress(35, f"Translating to {target_language}...")

            segments = self.translator.translate_segments(
                segments,
                source_language=detected_language,
                target_language=target_language
            )

            # Log some translations for verification
            for seg in segments[:3]:
                logger.info(
                    f"  Original: {seg.get('original_text', seg['text'])[:60]}"
                )
                logger.info(
                    f"  Translated: {seg.get('translated_text', '')[:60]}"
                )

            # ═══════════════════════════════════════════════════
            # STEP 6: Extract Speaker References (50%)
            # ═══════════════════════════════════════════════════
            self._check_cancelled()
            self._update_progress(45, "Extracting speaker voice references...")

            speaker_references = self.audio_extractor.extract_speaker_segments(
                vocals_path, segments
            )

            # ═══════════════════════════════════════════════════
            # STEP 7: Voice Cloning & TTS (80%)
            # ═══════════════════════════════════════════════════
            self._check_cancelled()
            self._update_progress(50, "Loading voice cloning model...")

            self.voice_cloner.load_model()

            total_segments = len(segments)
            for i, segment in enumerate(segments):
                self._check_cancelled()

                progress = 50 + (30 * (i + 1) / total_segments)
                self._update_progress(
                    progress,
                    f"Generating dubbed speech: segment {i+1}/{total_segments}"
                )

                speaker = segment.get('speaker', 'SPEAKER_00')
                ref_audio = speaker_references.get(
                    speaker,
                    list(speaker_references.values())[0] if speaker_references else vocals_path
                )

                segment = self.voice_cloner.generate_segment_audio(
                    segment=segment,
                    reference_audio_path=ref_audio,
                    target_language=target_language,
                    output_dir=segments_dir,
                    segment_index=i
                )

                segments[i] = segment

            # ═══════════════════════════════════════════════════
            # STEP 8: Mix Audio (90%)
            # ═══════════════════════════════════════════════════
            self._check_cancelled()
            self._update_progress(82, "Assembling dubbed audio track...")

            voice_track = self.audio_mixer.create_dubbed_track(
                segments, total_duration
            )

            self._update_progress(85, "Mixing voice with background audio...")

            mixed_audio = self.audio_mixer.mix_with_background(
                voice_track, background_path,
                os.path.join(job_dir, "final_mixed_audio.wav")
            )

            # ═══════════════════════════════════════════════════
            # STEP 9: Compose Final Video (95%)
            # ═══════════════════════════════════════════════════
            self._check_cancelled()
            self._update_progress(90, "Composing final video...")

            final_video = self.video_composer.compose(
                original_video_path=video_path,
                mixed_audio_path=mixed_audio,
                output_path=output_path
            )

            # ═══════════════════════════════════════════════════
            # STEP 10: Generate Subtitles (98%)
            # ═══════════════════════════════════════════════════
            if generate_subtitles:
                self._update_progress(95, "Generating subtitles...")

                srt_path = output_path.rsplit('.', 1)[0] + '.srt'
                generate_srt_subtitles(segments, srt_path, use_translated=True)

                # Also save original language subtitles
                srt_original = output_path.rsplit('.', 1)[0] + f'_original.srt'
                generate_srt_subtitles(segments, srt_original, use_translated=False)

            # ═══════════════════════════════════════════════════
            # DONE
            # ═══════════════════════════════════════════════════
            elapsed = time.time() - start_time
            self._update_progress(100, f"Done! Completed in {elapsed:.1f} seconds")

            logger.info(f"═══ Dubbing Complete ═══")
            logger.info(f"Output: {final_video}")
            logger.info(f"Time: {elapsed:.1f} seconds")
            logger.info(f"Segments processed: {len(segments)}")

            return final_video

        except InterruptedError:
            logger.info("Operation cancelled by user")
            raise

        except Exception as e:
            logger.error(f"Dubbing failed: {e}", exc_info=True)
            raise

        finally:
            # Cleanup voice cloner
            self.voice_cloner.cleanup()

    def cleanup_temp(self):
        """Clean up temporary files."""
        job_dir = os.path.join(self.temp_dir, "current_job")
        if os.path.exists(job_dir):
            shutil.rmtree(job_dir, ignore_errors=True)
            logger.info("Temporary files cleaned up")