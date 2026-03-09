"""Video composition - combine dubbed audio with original video."""

import os
import subprocess
from typing import Optional

from src.utils import logger


class VideoComposer:
    """Compose final dubbed video."""

    def __init__(self, config: dict):
        self.config = config
        out_config = config.get('output', {})
        self.video_codec = out_config.get('video_codec', 'libx264')
        self.audio_codec = out_config.get('audio_codec', 'aac')
        self.audio_bitrate = out_config.get('audio_bitrate', '320k')
        self.quality = out_config.get('quality', 'high')

    def compose(
        self,
        original_video_path: str,
        mixed_audio_path: str,
        output_path: str
    ) -> str:
        """
        Replace the audio in the original video with the dubbed audio.
        """
        logger.info("Composing final dubbed video...")

        # Quality presets
        quality_presets = {
            'low': {'crf': '28', 'preset': 'fast'},
            'medium': {'crf': '23', 'preset': 'medium'},
            'high': {'crf': '18', 'preset': 'slow'},
            'ultra': {'crf': '15', 'preset': 'veryslow'}
        }

        preset = quality_presets.get(self.quality, quality_presets['high'])

        cmd = [
            'ffmpeg', '-y',
            '-i', original_video_path,     # Original video
            '-i', mixed_audio_path,         # New dubbed audio
            '-c:v', 'copy',                 # Copy video stream (no re-encoding)
            '-c:a', self.audio_codec,       # Encode audio
            '-b:a', self.audio_bitrate,     # Audio bitrate
            '-map', '0:v:0',               # Take video from first input
            '-map', '1:a:0',               # Take audio from second input
            '-shortest',                    # Match shortest stream
            '-movflags', '+faststart',      # Web optimization
            output_path
        ]

        logger.info(f"Running FFmpeg: {' '.join(cmd)}")

        result = subprocess.run(
            cmd, capture_output=True, text=True
        )

        if result.returncode != 0:
            # If copy doesn't work, try re-encoding video
            logger.warning("Video copy failed, re-encoding...")
            cmd = [
                'ffmpeg', '-y',
                '-i', original_video_path,
                '-i', mixed_audio_path,
                '-c:v', self.video_codec,
                '-crf', preset['crf'],
                '-preset', preset['preset'],
                '-c:a', self.audio_codec,
                '-b:a', self.audio_bitrate,
                '-map', '0:v:0',
                '-map', '1:a:0',
                '-shortest',
                '-movflags', '+faststart',
                output_path
            ]

            result = subprocess.run(
                cmd, capture_output=True, text=True
            )

            if result.returncode != 0:
                raise RuntimeError(f"FFmpeg composition failed: {result.stderr}")

        logger.info(f"Final video saved: {output_path}")

        # Get output file size
        size = os.path.getsize(output_path)
        logger.info(f"Output file size: {size / (1024*1024):.1f} MB")

        return output_path

    def compose_with_subtitles(
        self,
        original_video_path: str,
        mixed_audio_path: str,
        subtitle_path: str,
        output_path: str,
        burn_subtitles: bool = False
    ) -> str:
        """Compose video with optional burned-in subtitles."""
        if burn_subtitles and subtitle_path:
            cmd = [
                'ffmpeg', '-y',
                '-i', original_video_path,
                '-i', mixed_audio_path,
                '-vf', f"subtitles={subtitle_path}:force_style='FontSize=20'",
                '-c:v', self.video_codec,
                '-crf', '18',
                '-preset', 'slow',
                '-c:a', self.audio_codec,
                '-b:a', self.audio_bitrate,
                '-map', '0:v:0',
                '-map', '1:a:0',
                '-shortest',
                output_path
            ]
        else:
            return self.compose(original_video_path, mixed_audio_path, output_path)

        result = subprocess.run(cmd, capture_output=True, text=True)

        if result.returncode != 0:
            logger.warning("Subtitle burning failed, composing without subtitles")
            return self.compose(original_video_path, mixed_audio_path, output_path)

        return output_path


def generate_srt_subtitles(segments: list, output_path: str, use_translated: bool = True):
    """Generate SRT subtitle file from segments."""
    with open(output_path, 'w', encoding='utf-8') as f:
        for i, seg in enumerate(segments, 1):
            text = seg.get('translated_text' if use_translated else 'text', seg.get('text', ''))
            start = _format_srt_time(seg['start'])
            end = _format_srt_time(seg['end'])

            f.write(f"{i}\n")
            f.write(f"{start} --> {end}\n")
            f.write(f"{text}\n\n")

    logger.info(f"Subtitles saved: {output_path}")


def _format_srt_time(seconds: float) -> str:
    """Format seconds to SRT time format."""
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    millis = int((seconds % 1) * 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"