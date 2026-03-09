"""Utility functions for AI Video Dubber"""

import os
import sys
import yaml
import logging
import hashlib
import subprocess
import shutil
from pathlib import Path
from typing import Optional, Dict, Any

import torch
import psutil


def setup_logging(log_level: str = "INFO") -> logging.Logger:
    """Set up logging configuration."""
    logger = logging.getLogger("AIVideoDubber")
    logger.setLevel(getattr(logging, log_level.upper()))

    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setLevel(getattr(logging, log_level.upper()))
        formatter = logging.Formatter(
            '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
            datefmt='%H:%M:%S'
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)

    return logger


logger = setup_logging()


def load_config(config_path: str = "config.yaml") -> Dict[str, Any]:
    """Load configuration from YAML file."""
    if not os.path.exists(config_path):
        logger.warning(f"Config file not found: {config_path}, using defaults")
        return get_default_config()

    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)

    return config


def get_default_config() -> Dict[str, Any]:
    """Return default configuration."""
    return {
        'general': {
            'temp_dir': 'temp',
            'output_dir': 'output',
            'models_dir': 'models',
            'max_threads': 4,
            'gpu_enabled': True
        },
        'speech_recognition': {
            'model': 'large-v3',
            'device': 'auto',
            'compute_type': 'float16',
            'language': 'auto',
            'beam_size': 5,
            'word_timestamps': True,
            'vad_filter': True
        },
        'translation': {
            'engine': 'argos',
            'target_language': 'en',
            'preserve_formatting': True
        },
        'voice_cloning': {
            'engine': 'coqui_xtts',
            'model': 'tts_models/multilingual/multi-dataset/xtts_v2',
            'min_clone_audio_seconds': 6,
            'max_clone_audio_seconds': 30,
            'speaker_segments': True
        },
        'tts': {
            'speed_adjustment': True,
            'sample_rate': 24000,
            'temperature': 0.65,
            'repetition_penalty': 5.0,
            'top_k': 50,
            'top_p': 0.85
        },
        'audio_mixing': {
            'background_volume': 0.8,
            'voice_volume': 1.0,
            'normalize': True,
            'target_loudness': -16.0,
            'crossfade_ms': 50
        },
        'source_separation': {
            'model': 'htdemucs',
            'two_stems': 'vocals'
        },
        'output': {
            'format': 'mp4',
            'video_codec': 'libx264',
            'audio_codec': 'aac',
            'audio_bitrate': '320k',
            'quality': 'high'
        }
    }


def get_device() -> str:
    """Determine best available device."""
    if torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(0)
        gpu_mem = torch.cuda.get_device_properties(0).total_mem / (1024**3)
        logger.info(f"GPU detected: {gpu_name} ({gpu_mem:.1f} GB)")
        return "cuda"
    else:
        logger.info("No GPU detected, using CPU (this will be slower)")
        return "cpu"


def get_compute_type(device: str) -> str:
    """Get optimal compute type for the device."""
    if device == "cuda":
        # Check GPU compute capability
        if torch.cuda.is_available():
            capability = torch.cuda.get_device_capability()
            if capability[0] >= 7:  # Volta or newer
                return "float16"
            else:
                return "float32"
    return "float32"


def ensure_dir(path: str) -> str:
    """Ensure directory exists, create if not."""
    os.makedirs(path, exist_ok=True)
    return path


def get_file_hash(filepath: str) -> str:
    """Get MD5 hash of a file."""
    hash_md5 = hashlib.md5()
    with open(filepath, "rb") as f:
        for chunk in iter(lambda: f.read(4096), b""):
            hash_md5.update(chunk)
    return hash_md5.hexdigest()


def get_video_info(video_path: str) -> Dict[str, Any]:
    """Get video file information using ffprobe."""
    try:
        result = subprocess.run(
            [
                'ffprobe', '-v', 'quiet', '-print_format', 'json',
                '-show_format', '-show_streams', video_path
            ],
            capture_output=True, text=True, check=True
        )
        import json
        info = json.loads(result.stdout)

        video_stream = None
        audio_stream = None

        for stream in info.get('streams', []):
            if stream['codec_type'] == 'video' and video_stream is None:
                video_stream = stream
            elif stream['codec_type'] == 'audio' and audio_stream is None:
                audio_stream = stream

        return {
            'duration': float(info['format'].get('duration', 0)),
            'size': int(info['format'].get('size', 0)),
            'format': info['format'].get('format_name', ''),
            'video': {
                'codec': video_stream.get('codec_name', '') if video_stream else '',
                'width': int(video_stream.get('width', 0)) if video_stream else 0,
                'height': int(video_stream.get('height', 0)) if video_stream else 0,
                'fps': eval(video_stream.get('r_frame_rate', '0/1')) if video_stream else 0,
            },
            'audio': {
                'codec': audio_stream.get('codec_name', '') if audio_stream else '',
                'sample_rate': int(audio_stream.get('sample_rate', 0)) if audio_stream else 0,
                'channels': int(audio_stream.get('channels', 0)) if audio_stream else 0,
            }
        }
    except Exception as e:
        logger.error(f"Error getting video info: {e}")
        return {}


def check_ffmpeg() -> bool:
    """Check if ffmpeg is installed and accessible."""
    return shutil.which('ffmpeg') is not None and shutil.which('ffprobe') is not None


def format_time(seconds: float) -> str:
    """Format seconds to HH:MM:SS.mmm"""
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = seconds % 60
    return f"{hours:02d}:{minutes:02d}:{secs:06.3f}"


def format_file_size(size_bytes: int) -> str:
    """Format file size to human readable."""
    for unit in ['B', 'KB', 'MB', 'GB']:
        if size_bytes < 1024.0:
            return f"{size_bytes:.1f} {unit}"
        size_bytes /= 1024.0
    return f"{size_bytes:.1f} TB"


def get_system_info() -> Dict[str, Any]:
    """Get system information."""
    info = {
        'cpu': {
            'cores': psutil.cpu_count(logical=False),
            'threads': psutil.cpu_count(logical=True),
            'usage': psutil.cpu_percent()
        },
        'ram': {
            'total': psutil.virtual_memory().total / (1024**3),
            'available': psutil.virtual_memory().available / (1024**3),
            'usage': psutil.virtual_memory().percent
        },
        'gpu': {
            'available': torch.cuda.is_available(),
            'name': torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'N/A',
            'memory': torch.cuda.get_device_properties(0).total_mem / (1024**3) if torch.cuda.is_available() else 0
        },
        'ffmpeg': check_ffmpeg()
    }
    return info