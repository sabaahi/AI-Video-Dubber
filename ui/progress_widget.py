"""Custom progress widget with detailed status."""

from PyQt6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLabel, 
    QProgressBar, QTextEdit, QPushButton
)
from PyQt6.QtCore import Qt, pyqtSignal


class ProgressWidget(QWidget):
    """Enhanced progress widget with step tracking."""
    
    cancel_requested = pyqtSignal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self._setup_ui()
        self.steps = []
        self.current_step = 0

    def _setup_ui(self):
        """Set up the widget UI."""
        layout = QVBoxLayout(self)
        
        # Overall progress
        overall_layout = QHBoxLayout()
        overall_layout.addWidget(QLabel("Overall Progress:"))
        
        self.overall_progress = QProgressBar()
        self.overall_progress.setRange(0, 100)
        overall_layout.addWidget(self.overall_progress, stretch=1)
        
        self.overall_label = QLabel("0%")
        self.overall_label.setMinimumWidth(50)
        overall_layout.addWidget(self.overall_label)
        
        layout.addLayout(overall_layout)
        
        # Current step
        self.step_label = QLabel("Ready")
        self.step_label.setObjectName("statusLabel")
        layout.addWidget(self.step_label)
        
        # Step progress
        step_layout = QHBoxLayout()
        step_layout.addWidget(QLabel("Current Step:"))
        
        self.step_progress = QProgressBar()
        self.step_progress.setRange(0, 100)
        step_layout.addWidget(self.step_progress, stretch=1)
        
        layout.addLayout(step_layout)
        
        # Detailed log
        self.log_text = QTextEdit()
        self.log_text.setReadOnly(True)
        self.log_text.setMaximumHeight(150)
        layout.addWidget(self.log_text)
        
        # Cancel button
        self.cancel_btn = QPushButton("Cancel")
        self.cancel_btn.setObjectName("cancelButton")
        self.cancel_btn.clicked.connect(self.cancel_requested.emit)
        self.cancel_btn.setEnabled(False)
        layout.addWidget(self.cancel_btn, alignment=Qt.AlignmentFlag.AlignRight)

    def set_steps(self, steps: list):
        """Set the processing steps."""
        self.steps = steps
        self.current_step = 0

    def start(self):
        """Start progress tracking."""
        self.overall_progress.setValue(0)
        self.step_progress.setValue(0)
        self.log_text.clear()
        self.cancel_btn.setEnabled(True)

    def update_progress(self, overall: float, message: str):
        """Update overall progress."""
        self.overall_progress.setValue(int(overall))
        self.overall_label.setText(f"{overall:.0f}%")
        self.step_label.setText(message)
        self.log_text.append(f"[{overall:.0f}%] {message}")

    def update_step(self, step: int, progress: float):
        """Update current step progress."""
        self.current_step = step
        self.step_progress.setValue(int(progress))

    def finish(self, success: bool = True):
        """Finish progress tracking."""
        if success:
            self.overall_progress.setValue(100)
            self.overall_label.setText("100%")
            self.step_label.setText("✓ Complete!")
        else:
            self.step_label.setText("✗ Failed")
        
        self.cancel_btn.setEnabled(False)