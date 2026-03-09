"""Settings dialog window."""

from PyQt6.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QFormLayout,
    QLabel, QPushButton, QComboBox, QSpinBox, QDoubleSpinBox,
    QCheckBox, QGroupBox, QTabWidget, QWidget, QLineEdit,
    QFileDialog, QMessageBox
)
from PyQt6.QtCore import Qt, pyqtSignal
import yaml

from src.utils import logger


class SettingsDialog(QDialog):
    """Advanced settings dialog."""
    
    settings_changed = pyqtSignal(dict)

    def __init__(self, config: dict, parent=None):
        super().__init__(parent)
        self.config = config.copy()
        self.setWindowTitle("Settings")
        self.setMinimumSize(600, 500)
        self._setup_ui()

    def _setup_ui(self):
        """Set up the dialog UI."""
        layout = QVBoxLayout(self)
        
        tabs = QTabWidget()
        
        # General tab
        general_tab = self._create_general_tab()
        tabs.addTab(general_tab, "General")
        
        # Models tab
        models_tab = self._create_models_tab()
        tabs.addTab(models_tab, "AI Models")
        
        # Audio tab
        audio_tab = self._create_audio_tab()
        tabs.addTab(audio_tab, "Audio Processing")
        
        # Performance tab
        perf_tab = self._create_performance_tab()
        tabs.addTab(perf_tab, "Performance")
        
        layout.addWidget(tabs)
        
        # Buttons
        btn_layout = QHBoxLayout()
        btn_layout.addStretch()
        
        save_btn = QPushButton("Save")
        save_btn.clicked.connect(self._save_settings)
        btn_layout.addWidget(save_btn)
        
        cancel_btn = QPushButton("Cancel")
        cancel_btn.setObjectName("secondaryButton")
        cancel_btn.clicked.connect(self.reject)
        btn_layout.addWidget(cancel_btn)
        
        layout.addLayout(btn_layout)

    def _create_general_tab(self) -> QWidget:
        """Create general settings tab."""
        widget = QWidget()
        layout = QVBoxLayout(widget)
        
        # Directories group
        dir_group = QGroupBox("Directories")
        dir_layout = QFormLayout(dir_group)
        
        self.temp_dir_edit = QLineEdit(self.config['general']['temp_dir'])
        dir_layout.addRow("Temp Directory:", self.temp_dir_edit)
        
        self.output_dir_edit = QLineEdit(self.config['general']['output_dir'])
        dir_layout.addRow("Output Directory:", self.output_dir_edit)
        
        self.models_dir_edit = QLineEdit(self.config['general']['models_dir'])
        dir_layout.addRow("Models Directory:", self.models_dir_edit)
        
        layout.addWidget(dir_group)
        
        # Language preferences
        lang_group = QGroupBox("Language Preferences")
        lang_layout = QFormLayout(lang_group)
        
        self.default_target_combo = QComboBox()
        self.default_target_combo.addItems(['en', 'es', 'fr', 'de', 'it', 'pt', 'ja', 'ko', 'zh'])
        lang_layout.addRow("Default Target Language:", self.default_target_combo)
        
        layout.addWidget(lang_group)
        layout.addStretch()
        
        return widget

    def _create_models_tab(self) -> QWidget:
        """Create models settings tab."""
        widget = QWidget()
        layout = QVBoxLayout(widget)
        
        # Whisper settings
        whisper_group = QGroupBox("Whisper (Speech Recognition)")
        whisper_layout = QFormLayout(whisper_group)
        
        self.whisper_model_combo = QComboBox()
        self.whisper_model_combo.addItems([
            'tiny', 'base', 'small', 'medium', 'large-v2', 'large-v3'
        ])
        current_model = self.config['speech_recognition'].get('model', 'large-v3')
        idx = self.whisper_model_combo.findText(current_model)
        if idx >= 0:
            self.whisper_model_combo.setCurrentIndex(idx)
        whisper_layout.addRow("Model Size:", self.whisper_model_combo)
        
        self.beam_size_spin = QSpinBox()
        self.beam_size_spin.setRange(1, 10)
        self.beam_size_spin.setValue(self.config['speech_recognition'].get('beam_size', 5))
        whisper_layout.addRow("Beam Size:", self.beam_size_spin)
        
        self.vad_check = QCheckBox("Enable VAD Filter")
        self.vad_check.setChecked(self.config['speech_recognition'].get('vad_filter', True))
        whisper_layout.addRow("", self.vad_check)
        
        layout.addWidget(whisper_group)
        
        # XTTS settings
        xtts_group = QGroupBox("XTTS v2 (Voice Cloning)")
        xtts_layout = QFormLayout(xtts_group)
        
        self.temp_spin = QDoubleSpinBox()
        self.temp_spin.setRange(0.1, 1.0)
        self.temp_spin.setSingleStep(0.05)
        self.temp_spin.setValue(self.config['tts'].get('temperature', 0.65))
        xtts_layout.addRow("Temperature:", self.temp_spin)
        
        self.rep_penalty_spin = QDoubleSpinBox()
        self.rep_penalty_spin.setRange(1.0, 10.0)
        self.rep_penalty_spin.setValue(self.config['tts'].get('repetition_penalty', 5.0))
        xtts_layout.addRow("Repetition Penalty:", self.rep_penalty_spin)
        
        layout.addWidget(xtts_group)
        layout.addStretch()
        
        return widget

    def _create_audio_tab(self) -> QWidget:
        """Create audio settings tab."""
        widget = QWidget()
        layout = QVBoxLayout(widget)
        
        # Source separation
        sep_group = QGroupBox("Source Separation")
        sep_layout = QFormLayout(sep_group)
        
        self.demucs_model_combo = QComboBox()
        self.demucs_model_combo.addItems(['htdemucs', 'htdemucs_ft', 'mdx_extra'])
        sep_layout.addRow("Demucs Model:", self.demucs_model_combo)
        
        layout.addWidget(sep_group)
        
        # Mixing
        mix_group = QGroupBox("Audio Mixing")
        mix_layout = QFormLayout(mix_group)
        
        self.bg_volume_spin = QDoubleSpinBox()
        self.bg_volume_spin.setRange(0.0, 1.0)
        self.bg_volume_spin.setSingleStep(0.1)
        self.bg_volume_spin.setValue(self.config['audio_mixing'].get('background_volume', 0.8))
        mix_layout.addRow("Background Volume:", self.bg_volume_spin)
        
        self.voice_volume_spin = QDoubleSpinBox()
        self.voice_volume_spin.setRange(0.0, 2.0)
        self.voice_volume_spin.setSingleStep(0.1)
        self.voice_volume_spin.setValue(self.config['audio_mixing'].get('voice_volume', 1.0))
        mix_layout.addRow("Voice Volume:", self.voice_volume_spin)
        
        self.loudness_spin = QDoubleSpinBox()
        self.loudness_spin.setRange(-30.0, 0.0)
        self.loudness_spin.setValue(self.config['audio_mixing'].get('target_loudness', -16.0))
        mix_layout.addRow("Target Loudness (LUFS):", self.loudness_spin)
        
        self.normalize_check = QCheckBox("Normalize Audio")
        self.normalize_check.setChecked(self.config['audio_mixing'].get('normalize', True))
        mix_layout.addRow("", self.normalize_check)
        
        layout.addWidget(mix_group)
        layout.addStretch()
        
        return widget

    def _create_performance_tab(self) -> QWidget:
        """Create performance settings tab."""
        widget = QWidget()
        layout = QVBoxLayout(widget)
        
        # GPU settings
        gpu_group = QGroupBox("GPU / CPU Settings")
        gpu_layout = QFormLayout(gpu_group)
        
        self.gpu_check = QCheckBox("Use GPU if available")
        self.gpu_check.setChecked(self.config['general'].get('gpu_enabled', True))
        gpu_layout.addRow("", self.gpu_check)
        
        self.threads_spin = QSpinBox()
        self.threads_spin.setRange(1, 16)
        self.threads_spin.setValue(self.config['general'].get('max_threads', 4))
        gpu_layout.addRow("Max CPU Threads:", self.threads_spin)
        
        layout.addWidget(gpu_group)
        
        # Video output
        video_group = QGroupBox("Video Output")
        video_layout = QFormLayout(video_group)
        
        self.quality_combo = QComboBox()
        self.quality_combo.addItems(['low', 'medium', 'high', 'ultra'])
        current_quality = self.config['output'].get('quality', 'high')
        idx = self.quality_combo.findText(current_quality)
        if idx >= 0:
            self.quality_combo.setCurrentIndex(idx)
        video_layout.addRow("Output Quality:", self.quality_combo)
        
        self.codec_combo = QComboBox()
        self.codec_combo.addItems(['libx264', 'libx265', 'h264_nvenc'])
        video_layout.addRow("Video Codec:", self.codec_combo)
        
        layout.addWidget(video_group)
        layout.addStretch()
        
        return widget

    def _save_settings(self):
        """Save settings and emit signal."""
        # Update config dict
        self.config['general']['temp_dir'] = self.temp_dir_edit.text()
        self.config['general']['output_dir'] = self.output_dir_edit.text()
        self.config['general']['models_dir'] = self.models_dir_edit.text()
        self.config['general']['gpu_enabled'] = self.gpu_check.isChecked()
        self.config['general']['max_threads'] = self.threads_spin.value()
        
        self.config['speech_recognition']['model'] = self.whisper_model_combo.currentText()
        self.config['speech_recognition']['beam_size'] = self.beam_size_spin.value()
        self.config['speech_recognition']['vad_filter'] = self.vad_check.isChecked()
        
        self.config['tts']['temperature'] = self.temp_spin.value()
        self.config['tts']['repetition_penalty'] = self.rep_penalty_spin.value()
        
        self.config['audio_mixing']['background_volume'] = self.bg_volume_spin.value()
        self.config['audio_mixing']['voice_volume'] = self.voice_volume_spin.value()
        self.config['audio_mixing']['target_loudness'] = self.loudness_spin.value()
        self.config['audio_mixing']['normalize'] = self.normalize_check.isChecked()
        
        self.config['output']['quality'] = self.quality_combo.currentText()
        
        # Save to file
        try:
            with open('config.yaml', 'w') as f:
                yaml.dump(self.config, f, default_flow_style=False)
            
            self.settings_changed.emit(self.config)
            
            QMessageBox.information(
                self, "Settings Saved",
                "Settings have been saved successfully!"
            )
            
            self.accept()
            
        except Exception as e:
            QMessageBox.critical(
                self, "Error",
                f"Failed to save settings: {e}"
            )