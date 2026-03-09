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

Installation Guide
Step 1 — Install Python

Download Python from:

https://www.python.org/downloads/

During installation enable:

✔ Add Python to PATH

Step 2 — Install FFmpeg

Download FFmpeg from:

https://ffmpeg.org/download.html

Add the FFmpeg bin folder to your system PATH.

Step 3 — Clone the Repository
git clone https://github.com/yourusername/AI-Video-Dubber.git
cd AI-Video-Dubber
Step 4 — Install Dependencies

Run:

install.bat

This will:

create a virtual environment

install required Python libraries

Step 5 — Start the Application

Run:

run.bat

or

python main.py
How To Use The Application

Follow these steps to dub a video:

1️⃣ Launch the application

Run:

run.bat

The graphical interface will open.

2️⃣ Select a Video File

Click the Browse / Select Video button and choose a video file from your computer.

Supported formats typically include:

MP4

MKV

MOV

AVI

3️⃣ Choose Target Language

Select the language you want the video to be dubbed into.

Example:

English

Hindi

4️⃣ Start the Dubbing Process

Click the Start Dubbing button.

The system will perform the following steps:

Extract audio from the video

Convert speech to text

Translate the text

Generate AI speech

Replace the original audio

5️⃣ Wait for Processing

Depending on the video length and system hardware, processing may take some time.

Progress will be displayed in the application.

6️⃣ Get the Dubbed Video

After completion, the dubbed video will be saved automatically.

The output location can be configured in:

config.yaml
Configuration

The file config.yaml allows you to modify application settings such as:

temporary folders

output directories

default language

AI models

Example:

translation:
  default_target: hi
Troubleshooting
Application does not start

Make sure:

Python is installed

Dependencies are installed

You ran install.bat

Video processing fails

Check that:

FFmpeg is installed

FFmpeg is added to system PATH

GPU not detected

Ensure:

NVIDIA drivers are installed

CUDA compatible PyTorch is installed

Notes

Large videos may require significant RAM and disk space.

Processing time depends on video duration and system hardware.

Temporary files are stored in the temp folder during processing.

License

This project is provided for educational and research purposes.

Author

Muhammad Akbar

Computer Science Student
