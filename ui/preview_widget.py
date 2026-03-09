"""Video preview widget."""

from PyQt6.QtWidgets import QWidget, QVBoxLayout, QLabel, QPushButton, QHBoxLayout
from PyQt6.QtCore import Qt, QTimer
from PyQt6.QtGui import QPixmap, QImage
import os


class PreviewWidget(QWidget):
    """Video preview widget with playback controls."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.video_path = None
        self._setup_ui()

    def _setup_ui(self):
        """Set up the widget UI."""
        layout = QVBoxLayout(self)
        
        # Video display
        self.video_label = QLabel("No video loaded")
        self.video_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.video_label.setMinimumSize(640, 360)
        self.video_label.setStyleSheet(
            "QLabel { background-color: #0d1117; border: 2px solid #16213e; border-radius: 8px; }"
        )
        layout.addWidget(self.video_label)
        
        # Info label
        self.info_label = QLabel("")
        self.info_label.setObjectName("statusLabel")
        self.info_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(self.info_label)
        
        # Controls (placeholder - full video player would use Qt Multimedia)
        controls = QHBoxLayout()
        
        self.play_btn = QPushButton("▶ Play")
        self.play_btn.setEnabled(False)
        controls.addWidget(self.play_btn)
        
        self.open_btn = QPushButton("Open in Player")
        self.open_btn.setEnabled(False)
        self.open_btn.clicked.connect(self._open_external)
        controls.addWidget(self.open_btn)
        
        controls.addStretch()
        layout.addLayout(controls)

    def load_video(self, video_path: str):
        """Load a video file for preview."""
        self.video_path = video_path
        
        if not os.path.exists(video_path):
            self.video_label.setText("Video file not found")
            return
        
        # Get video thumbnail using ffmpeg
        try:
            import subprocess
            import tempfile
            
            thumb_path = tempfile.mktemp(suffix='.jpg')
            cmd = [
                'ffmpeg', '-i', video_path, '-ss', '00:00:01',
                '-vframes', '1', '-q:v', '2', thumb_path
            ]
            
            subprocess.run(cmd, capture_output=True, timeout=10)
            
            if os.path.exists(thumb_path):
                pixmap = QPixmap(thumb_path)
                scaled = pixmap.scaled(
                    640, 360,
                    Qt.AspectRatioMode.KeepAspectRatio,
                    Qt.TransformationMode.SmoothTransformation
                )
                self.video_label.setPixmap(scaled)
                os.remove(thumb_path)
            
        except Exception as e:
            self.video_label.setText(f"Preview unavailable\n{os.path.basename(video_path)}")
        
        self.info_label.setText(f"Loaded: {os.path.basename(video_path)}")
        self.play_btn.setEnabled(True)
        self.open_btn.setEnabled(True)

    def _open_external(self):
        """Open video in external player."""
        if self.video_path and os.path.exists(self.video_path):
            os.startfile(self.video_path)

    def clear(self):
        """Clear the preview."""
        self.video_path = None
        self.video_label.clear()
        self.video_label.setText("No video loaded")
        self.info_label.setText("")
        self.play_btn.setEnabled(False)
        self.open_btn.setEnabled(False)