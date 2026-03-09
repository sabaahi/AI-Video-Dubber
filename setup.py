"""Setup script for AI Video Dubber."""

import subprocess
import sys
import os


def install_requirements():
    """Install Python requirements."""
    print("═" * 60)
    print("  AI Video Dubber - Setup")
    print("═" * 60)
    print()

    # Upgrade pip
    print("[1/4] Upgrading pip...")
    subprocess.check_call([sys.executable, '-m', 'pip', 'install', '--upgrade', 'pip'])

    # Install PyTorch with CUDA support
    print("\n[2/4] Installing PyTorch with CUDA support...")
    print("  (This enables GPU acceleration for much faster processing)")
    try:
        subprocess.check_call([
            sys.executable, '-m', 'pip', 'install',
            'torch', 'torchaudio',
            '--index-url', 'https://download.pytorch.org/whl/cu121'
        ])
    except Exception:
        print("  CUDA installation failed, installing CPU version...")
        subprocess.check_call([
            sys.executable, '-m', 'pip', 'install', 'torch', 'torchaudio'
        ])

    # Install main requirements
    print("\n[3/4] Installing dependencies...")
    subprocess.check_call([
        sys.executable, '-m', 'pip', 'install', '-r', 'requirements.txt'
    ])

    # Create directories
    print("\n[4/4] Creating directories...")
    for d in ['models', 'temp', 'output', 'ui/resources']:
        os.makedirs(d, exist_ok=True)
        print(f"  Created: {d}/")

    print()
    print("═" * 60)
    print("  Setup Complete!")
    print("═" * 60)
    print()
    print("IMPORTANT: You also need FFmpeg installed!")
    print("  Download from: https://ffmpeg.org/download.html")
    print("  Or install via: winget install ffmpeg")
    print()
    print("To run the application:")
    print(f"  {sys.executable} main.py")
    print()


if __name__ == '__main__':
    install_requirements()