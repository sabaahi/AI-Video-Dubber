# 🎬 AI Video Dubber

**Realistic AI-powered video dubbing with perfect voice cloning.**

> Dub any video into 40+ languages with voices that sound like the original speakers — not robotic TTS.

![Python](https://img.shields.io/badge/Python-3.9+-blue.svg)
![License](https://img.shields.io/badge/License-MIT-green.svg)
![Platform](https://img.shields.io/badge/Platform-Windows-lightgrey.svg)

---

## ✨ Features

| Feature | Technology | Description |
|---------|-----------|-------------|
| 🎤 **Speech Recognition** | Whisper Large-V3 | State-of-the-art transcription with word-level timestamps |
| 🗣️ **Voice Cloning** | Coqui XTTS v2 | Clone any voice from just 6 seconds of audio |
| 🎵 **Source Separation** | Meta Demucs | Separate vocals from background music/effects |
| 🌍 **Translation** | Argos Translate | Offline translation supporting 40+ languages |
| 🎚️ **Pro Audio Mixing** | Custom DSP | Ducking, loudness normalization, crossfading |
| 👥 **Multi-Speaker** | Auto Detection | Detects and clones each speaker separately |
| 📝 **Subtitles** | Auto Generated | SRT files in both original and target language |

## 🚀 Quick Start

### Prerequisites

- **Windows 10/11** (64-bit)
- **Python 3.9+** — [Download](https://python.org)
- **FFmpeg** — [Download](https://ffmpeg.org/download.html) or `winget install ffmpeg`
- **NVIDIA GPU** (recommended) — 6+ GB VRAM for best performance
  - CPU-only works but is 5-10x slower

### Installation

```bash
# Clone the repository
git clone https://github.com/yourusername/ai-video-dubber.git
cd ai-video-dubber

# Run the setup script (installs everything)
python setup.py

# Launch the application
python main.py