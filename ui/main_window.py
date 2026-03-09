"""Main application window for AI Video Dubber."""

import os
import sys
import json
from typing import Optional

from PyQt6.QtWidgets import (
    QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QLabel, QPushButton, QComboBox, QLineEdit, QTextEdit,
    QProgressBar, QFileDialog, QGroupBox, QCheckBox,
    QTabWidget, QSlider, QSpinBox, QDoubleSpinBox,
    QMessageBox, QStatusBar, QMenuBar, QMenu,
    QSplitter, QFrame, QApplication
)
from PyQt6.QtCore import (
    Qt, QThread, pyqtSignal, QSize, QTimer
)
from PyQt6.QtGui import (
    QAction, QFont, QIcon, QPixmap, QDragEnterEvent, QDropEvent
)

from src.pipeline import DubbingPipeline
from src.translator import Translator
from src.utils import (
    load_config, get_system_info, check_ffmpeg,
    get_video_info, format_file_size, format_time, logger
)


class ModelLoaderThread(QThread):
    """Background thread for loading heavy AI models."""
    
    finished = pyqtSignal()
    error = pyqtSignal(str)
    progress = pyqtSignal(str)
    
    def __init__(self, pipeline: DubbingPipeline):
        super().__init__()
        self.pipeline = pipeline
        self._is_running = True
    
    def run(self):
        """Run model loading in background."""
        import time
        import os
        
        os.environ['OMP_NUM_THREADS'] = '1'
        os.environ['MKL_NUM_THREADS'] = '1'
        os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'
        
        try:
            print("\n" + "=" * 50)
            print("[ModelLoaderThread] Starting model loading...")
            print("=" * 50)
            
            time.sleep(0.5)
            
            if not self._is_running:
                return
            
            # ═══════════════════════════════════════════════════
            # STEP 1: Load Whisper
            # ═══════════════════════════════════════════════════
            self.progress.emit("Loading Whisper speech recognition model...")
            print("[ModelLoaderThread] Loading Whisper model...")
            
            try:
                self.pipeline.speech_recognizer.load_model()
                print("[ModelLoaderThread] ✓ Whisper model loaded!")
            except Exception as e:
                print(f"[ModelLoaderThread] ✗ Whisper load failed: {e}")
                import traceback
                traceback.print_exc()
                self.error.emit(f"Whisper model failed: {str(e)}")
                return
            
            if not self._is_running:
                return
            
            time.sleep(1.0)
            
            # ═══════════════════════════════════════════════════
            # STEP 2: Load XTTS Voice Cloning
            # ═══════════════════════════════════════════════════
            self.progress.emit("Loading XTTS voice cloning model...")
            print("[ModelLoaderThread] Loading XTTS voice cloning model...")
            
            try:
                self.pipeline.voice_cloner.load_model()
                print("[ModelLoaderThread] ✓ XTTS model loaded!")
            except Exception as e:
                print(f"[ModelLoaderThread] ✗ XTTS load failed: {e}")
                import traceback
                traceback.print_exc()
                self.error.emit(f"Voice cloning model failed: {str(e)}")
                return
            
            if not self._is_running:
                return
            
            time.sleep(1.0)
            
            # ═══════════════════════════════════════════════════
            # STEP 3: Load NLLB-200 Translation (NEW!)
            # ═══════════════════════════════════════════════════
            self.progress.emit("Loading NLLB-200 translation model (1.2GB, ~30 seconds)...")
            print("[ModelLoaderThread] Loading NLLB-200 translation model...")
            
            try:
                from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
                
                print("[DEBUG] Loading NLLB-200 tokenizer...")
                tokenizer = AutoTokenizer.from_pretrained(
                    "facebook/nllb-200-distilled-600M",
                    src_lang="eng_Latn",
                    local_files_only=True
                )
                
                print("[DEBUG] Loading NLLB-200 model...")
                model = AutoModelForSeq2SeqLM.from_pretrained(
                    "facebook/nllb-200-distilled-600M",
                    local_files_only=True
                )
                
                # Store in pipeline translator
                self.pipeline.translator._nllb_tokenizer = tokenizer
                self.pipeline.translator._nllb_model = model
                
                print("[ModelLoaderThread] ✓ NLLB-200 model loaded!")
                
            except Exception as e:
                print(f"[ModelLoaderThread] ⚠ NLLB-200 preload failed: {e}")
                # Don't fail completely - it will try to load during translation
                import traceback
                traceback.print_exc()
            
            if not self._is_running:
                return
            
            print("[ModelLoaderThread] ✓✓✓ All models loaded successfully!")
            print("=" * 50 + "\n")
            self.finished.emit()
            
        except Exception as e:
            print(f"[ModelLoaderThread] ✗✗✗ FATAL ERROR: {e}")
            import traceback
            traceback.print_exc()
            self.error.emit(str(e))
    
    def stop(self):
        """Stop the loading process."""
        self._is_running = False


class DubbingWorker(QThread):
    """Background worker thread for dubbing pipeline."""

    progress_updated = pyqtSignal(float, str)
    status_updated = pyqtSignal(str)
    finished = pyqtSignal(str)  # output path
    error = pyqtSignal(str)

    def __init__(
        self, pipeline: DubbingPipeline,
        video_path: str, target_language: str,
        source_language: Optional[str] = None,
        output_path: Optional[str] = None,
        generate_subtitles: bool = True
    ):
        super().__init__()
        self.pipeline = pipeline
        self.video_path = video_path
        self.target_language = target_language
        self.source_language = source_language
        self.output_path = output_path
        self.generate_subtitles = generate_subtitles

    def run(self):
        try:
            self.pipeline.set_progress_callback(
                lambda p, m: self.progress_updated.emit(p, m)
            )
            self.pipeline.set_status_callback(
                lambda s: self.status_updated.emit(s)
            )

            result = self.pipeline.dub_video(
                video_path=self.video_path,
                target_language=self.target_language,
                source_language=self.source_language if self.source_language != 'auto' else None,
                output_path=self.output_path,
                generate_subtitles=self.generate_subtitles
            )

            self.finished.emit(result)

        except InterruptedError:
            self.error.emit("Operation cancelled by user")

        except Exception as e:
            logger.error(f"Dubbing error: {e}", exc_info=True)
            self.error.emit(str(e))


class MainWindow(QMainWindow):
    """Main application window."""

    def __init__(self):
        super().__init__()

        self.config = load_config()
        self.pipeline = None  # Will be created when needed
        self.worker = None
        self.model_loader = None
        self.current_video_path = None

        self.setWindowTitle("AI Video Dubber - Realistic Voice Cloning")
        self.setMinimumSize(1000, 750)
        self.resize(1200, 850)

        # Accept drag and drop
        self.setAcceptDrops(True)

        self._setup_menu()
        self._setup_ui()
        self._setup_status_bar()
        self._check_dependencies()

    def _setup_menu(self):
        """Set up menu bar."""
        menubar = self.menuBar()

        # File menu
        file_menu = menubar.addMenu("&File")

        open_action = QAction("&Open Video", self)
        open_action.setShortcut("Ctrl+O")
        open_action.triggered.connect(self._browse_video)
        file_menu.addAction(open_action)

        file_menu.addSeparator()

        exit_action = QAction("E&xit", self)
        exit_action.setShortcut("Ctrl+Q")
        exit_action.triggered.connect(self.close)
        file_menu.addAction(exit_action)

        # Tools menu
        tools_menu = menubar.addMenu("&Tools")

        cleanup_action = QAction("Clean &Temp Files", self)
        cleanup_action.triggered.connect(self._cleanup_temp)
        tools_menu.addAction(cleanup_action)

        sysinfo_action = QAction("&System Info", self)
        sysinfo_action.triggered.connect(self._show_system_info)
        tools_menu.addAction(sysinfo_action)

        # Help menu
        help_menu = menubar.addMenu("&Help")

        about_action = QAction("&About", self)
        about_action.triggered.connect(self._show_about)
        help_menu.addAction(about_action)

    def _setup_ui(self):
        """Set up the main user interface."""
        central_widget = QWidget()
        self.setCentralWidget(central_widget)

        main_layout = QVBoxLayout(central_widget)
        main_layout.setContentsMargins(20, 15, 20, 15)
        main_layout.setSpacing(12)

        # ═══════════════════════════════════════
        # Title
        # ═══════════════════════════════════════
        title_layout = QHBoxLayout()

        title_label = QLabel("🎬 AI Video Dubber")
        title_label.setObjectName("titleLabel")
        title_layout.addWidget(title_label)

        subtitle_label = QLabel("Realistic voice cloning & dubbing")
        subtitle_label.setObjectName("subtitleLabel")
        subtitle_label.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        title_layout.addWidget(subtitle_label)

        main_layout.addLayout(title_layout)

        # ═══════════════════════════════════════
        # Tabs
        # ═══════════════════════════════════════
        tabs = QTabWidget()

        # --- Dubbing Tab ---
        dub_tab = QWidget()
        dub_layout = QVBoxLayout(dub_tab)
        dub_layout.setSpacing(12)

        # Input Section
        input_group = QGroupBox("📁 Input Video")
        input_layout = QHBoxLayout(input_group)

        self.video_path_edit = QLineEdit()
        self.video_path_edit.setPlaceholderText(
            "Drag & drop a video file here, or click Browse..."
        )
        self.video_path_edit.setReadOnly(True)
        input_layout.addWidget(self.video_path_edit, stretch=1)

        browse_btn = QPushButton("Browse")
        browse_btn.setObjectName("secondaryButton")
        browse_btn.clicked.connect(self._browse_video)
        input_layout.addWidget(browse_btn)

        dub_layout.addWidget(input_group)

        # Video Info
        self.video_info_label = QLabel("No video loaded")
        self.video_info_label.setObjectName("statusLabel")
        dub_layout.addWidget(self.video_info_label)

        # Language Settings
        lang_group = QGroupBox("🌍 Language Settings")
        lang_layout = QHBoxLayout(lang_group)

        # Source language
        src_layout = QVBoxLayout()
        src_layout.addWidget(QLabel("Source Language:"))
        self.source_lang_combo = QComboBox()
        self.source_lang_combo.addItem("Auto Detect", "auto")
        for code, name in sorted(Translator.LANGUAGE_NAMES.items(), key=lambda x: x[1]):
            self.source_lang_combo.addItem(f"{name} ({code})", code)
        src_layout.addWidget(self.source_lang_combo)
        lang_layout.addLayout(src_layout)

        # Arrow
        arrow_label = QLabel("  ➡️  ")
        arrow_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        arrow_label.setStyleSheet("font-size: 24px;")
        lang_layout.addWidget(arrow_label)

        # Target language
        tgt_layout = QVBoxLayout()
        tgt_layout.addWidget(QLabel("Target Language:"))
        self.target_lang_combo = QComboBox()
        for code, name in sorted(Translator.LANGUAGE_NAMES.items(), key=lambda x: x[1]):
            self.target_lang_combo.addItem(f"{name} ({code})", code)
        # Default to English
        idx = self.target_lang_combo.findData('en')
        if idx >= 0:
            self.target_lang_combo.setCurrentIndex(idx)
        tgt_layout.addWidget(self.target_lang_combo)
        lang_layout.addLayout(tgt_layout)

        dub_layout.addWidget(lang_group)

        # Options
        options_group = QGroupBox("⚙️ Options")
        options_layout = QHBoxLayout(options_group)

        self.subtitle_check = QCheckBox("Generate subtitles (.srt)")
        self.subtitle_check.setChecked(True)
        options_layout.addWidget(self.subtitle_check)

        self.quality_combo = QComboBox()
        self.quality_combo.addItems(["Low (Fast)", "Medium", "High (Recommended)", "Ultra (Slow)"])
        self.quality_combo.setCurrentIndex(2)
        options_layout.addWidget(QLabel("Quality:"))
        options_layout.addWidget(self.quality_combo)

        options_layout.addStretch()

        dub_layout.addWidget(options_group)

        # Output
        output_group = QGroupBox("💾 Output")
        output_layout = QHBoxLayout(output_group)

        self.output_path_edit = QLineEdit()
        self.output_path_edit.setPlaceholderText("Auto-generated (or choose custom path)")
        output_layout.addWidget(self.output_path_edit, stretch=1)

        output_browse_btn = QPushButton("Browse")
        output_browse_btn.setObjectName("secondaryButton")
        output_browse_btn.clicked.connect(self._browse_output)
        output_layout.addWidget(output_browse_btn)

        dub_layout.addWidget(output_group)

        # Action Buttons
        btn_layout = QHBoxLayout()
        btn_layout.addStretch()

        self.start_btn = QPushButton("🎙️  Start Dubbing")
        self.start_btn.setMinimumSize(200, 50)
        self.start_btn.setStyleSheet("font-size: 16px;")
        self.start_btn.clicked.connect(self._start_dubbing)
        btn_layout.addWidget(self.start_btn)

        self.cancel_btn = QPushButton("Cancel")
        self.cancel_btn.setObjectName("cancelButton")
        self.cancel_btn.setMinimumSize(120, 50)
        self.cancel_btn.clicked.connect(self._cancel_dubbing)
        self.cancel_btn.setEnabled(False)
        btn_layout.addWidget(self.cancel_btn)

        btn_layout.addStretch()
        dub_layout.addLayout(btn_layout)

        # Progress
        progress_group = QGroupBox("📊 Progress")
        progress_layout = QVBoxLayout(progress_group)

        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.progress_bar.setFormat("%p% - %v of 100")
        progress_layout.addWidget(self.progress_bar)

        self.progress_label = QLabel("Ready")
        self.progress_label.setObjectName("statusLabel")
        progress_layout.addWidget(self.progress_label)

        dub_layout.addWidget(progress_group)

        tabs.addTab(dub_tab, "🎬 Dubbing")

        # --- Settings Tab ---
        settings_tab = QWidget()
        settings_layout = QVBoxLayout(settings_tab)
        settings_layout.setSpacing(10)

        # Whisper Settings
        whisper_group = QGroupBox("🎤 Speech Recognition (Whisper)")
        whisper_layout = QHBoxLayout(whisper_group)

        whisper_layout.addWidget(QLabel("Model:"))
        self.whisper_model_combo = QComboBox()
        self.whisper_model_combo.addItems([
            "tiny (fastest, least accurate)",
            "base",
            "small",
            "medium",
            "large-v2",
            "large-v3 (best accuracy)"
        ])
        self.whisper_model_combo.setCurrentIndex(5)
        whisper_layout.addWidget(self.whisper_model_combo)

        whisper_layout.addWidget(QLabel("Beam Size:"))
        self.beam_size_spin = QSpinBox()
        self.beam_size_spin.setRange(1, 10)
        self.beam_size_spin.setValue(5)
        whisper_layout.addWidget(self.beam_size_spin)

        settings_layout.addWidget(whisper_group)

        # Voice Cloning Settings
        voice_group = QGroupBox("🗣️ Voice Cloning (XTTS v2)")
        voice_layout = QVBoxLayout(voice_group)

        row1 = QHBoxLayout()
        row1.addWidget(QLabel("Temperature:"))
        self.temp_spin = QDoubleSpinBox()
        self.temp_spin.setRange(0.1, 1.0)
        self.temp_spin.setSingleStep(0.05)
        self.temp_spin.setValue(0.65)
        row1.addWidget(self.temp_spin)

        row1.addWidget(QLabel("Repetition Penalty:"))
        self.rep_penalty_spin = QDoubleSpinBox()
        self.rep_penalty_spin.setRange(1.0, 10.0)
        self.rep_penalty_spin.setSingleStep(0.5)
        self.rep_penalty_spin.setValue(5.0)
        row1.addWidget(self.rep_penalty_spin)
        voice_layout.addLayout(row1)

        row2 = QHBoxLayout()
        row2.addWidget(QLabel("Top-K:"))
        self.topk_spin = QSpinBox()
        self.topk_spin.setRange(1, 100)
        self.topk_spin.setValue(50)
        row2.addWidget(self.topk_spin)

        row2.addWidget(QLabel("Top-P:"))
        self.topp_spin = QDoubleSpinBox()
        self.topp_spin.setRange(0.1, 1.0)
        self.topp_spin.setSingleStep(0.05)
        self.topp_spin.setValue(0.85)
        row2.addWidget(self.topp_spin)

        self.speed_adjust_check = QCheckBox("Auto-adjust speed to match timing")
        self.speed_adjust_check.setChecked(True)
        row2.addWidget(self.speed_adjust_check)
        voice_layout.addLayout(row2)

        settings_layout.addWidget(voice_group)

        # Audio Mixing Settings
        mix_group = QGroupBox("🎚️ Audio Mixing")
        mix_layout = QHBoxLayout(mix_group)

        mix_layout.addWidget(QLabel("Background Volume:"))
        self.bg_volume_slider = QSlider(Qt.Orientation.Horizontal)
        self.bg_volume_slider.setRange(0, 100)
        self.bg_volume_slider.setValue(80)
        self.bg_volume_label = QLabel("80%")
        self.bg_volume_slider.valueChanged.connect(
            lambda v: self.bg_volume_label.setText(f"{v}%")
        )
        mix_layout.addWidget(self.bg_volume_slider)
        mix_layout.addWidget(self.bg_volume_label)

        mix_layout.addWidget(QLabel("Voice Volume:"))
        self.voice_volume_slider = QSlider(Qt.Orientation.Horizontal)
        self.voice_volume_slider.setRange(0, 150)
        self.voice_volume_slider.setValue(100)
        self.voice_volume_label = QLabel("100%")
        self.voice_volume_slider.valueChanged.connect(
            lambda v: self.voice_volume_label.setText(f"{v}%")
        )
        mix_layout.addWidget(self.voice_volume_slider)
        mix_layout.addWidget(self.voice_volume_label)

        settings_layout.addWidget(mix_group)

        # Translation settings
        trans_group = QGroupBox("🌐 Translation")
        trans_layout = QHBoxLayout(trans_group)

        trans_layout.addWidget(QLabel("Engine:"))
        self.trans_engine_combo = QComboBox()
        self.trans_engine_combo.addItems([
            "NLLB",
            "Google Translate (Online)"
        ])
        trans_layout.addWidget(self.trans_engine_combo)

        settings_layout.addWidget(trans_group)
        settings_layout.addStretch()

        tabs.addTab(settings_tab, "⚙️ Settings")

        # --- Log Tab ---
        log_tab = QWidget()
        log_layout = QVBoxLayout(log_tab)

        self.log_text = QTextEdit()
        self.log_text.setReadOnly(True)
        self.log_text.setFont(QFont("Cascadia Code", 10))
        log_layout.addWidget(self.log_text)

        clear_log_btn = QPushButton("Clear Log")
        clear_log_btn.setObjectName("secondaryButton")
        clear_log_btn.clicked.connect(self.log_text.clear)
        log_layout.addWidget(clear_log_btn, alignment=Qt.AlignmentFlag.AlignRight)

        tabs.addTab(log_tab, "📋 Log")

        main_layout.addWidget(tabs)

        # Set up log handler to capture output
        self._setup_log_capture()

    def _setup_status_bar(self):
        """Set up the status bar."""
        status_bar = self.statusBar()

        self.gpu_label = QLabel()
        status_bar.addPermanentWidget(self.gpu_label)

        self.ffmpeg_label = QLabel()
        status_bar.addPermanentWidget(self.ffmpeg_label)

    def _setup_log_capture(self):
        """Capture logger output to the log widget."""
        import logging

        class QtLogHandler(logging.Handler):
            def __init__(self, text_widget):
                super().__init__()
                self.text_widget = text_widget

            def emit(self, record):
                msg = self.format(record)
                # Color code by level
                if record.levelno >= logging.ERROR:
                    color = "#ff6b6b"
                elif record.levelno >= logging.WARNING:
                    color = "#ffd93d"
                elif record.levelno >= logging.INFO:
                    color = "#6bcb77"
                else:
                    color = "#c9d1d9"

                self.text_widget.append(
                    f'<span style="color: {color};">{msg}</span>'
                )

        handler = QtLogHandler(self.log_text)
        handler.setFormatter(logging.Formatter(
            '%(asctime)s [%(levelname)s] %(message)s',
            datefmt='%H:%M:%S'
        ))
        logger.addHandler(handler)

    def _check_dependencies(self):
        """Check system dependencies and update status bar."""
        import torch

        # GPU check
        if torch.cuda.is_available():
            gpu_name = torch.cuda.get_device_name(0)
            self.gpu_label.setText(f"🟢 GPU: {gpu_name}")
            self.gpu_label.setStyleSheet("color: #6bcb77;")
        else:
            self.gpu_label.setText("🟡 CPU Only (slower)")
            self.gpu_label.setStyleSheet("color: #ffd93d;")

        # FFmpeg check
        if check_ffmpeg():
            self.ffmpeg_label.setText("🟢 FFmpeg: Ready")
            self.ffmpeg_label.setStyleSheet("color: #6bcb77;")
        else:
            self.ffmpeg_label.setText("🔴 FFmpeg: Not Found!")
            self.ffmpeg_label.setStyleSheet("color: #ff6b6b;")

    # ═══════════════════════════════════════════
    # Drag and Drop
    # ═══════════════════════════════════════════
    def dragEnterEvent(self, event: QDragEnterEvent):
        if event.mimeData().hasUrls():
            urls = event.mimeData().urls()
            if urls and urls[0].toLocalFile().lower().endswith(
                ('.mp4', '.mkv', '.avi', '.mov', '.webm', '.flv', '.wmv')
            ):
                event.acceptProposedAction()

    def dropEvent(self, event: QDropEvent):
        urls = event.mimeData().urls()
        if urls:
            file_path = urls[0].toLocalFile()
            self._load_video(file_path)

    # ═══════════════════════════════════════════
    # Actions
    # ═══════════════════════════════════════════
    def _browse_video(self):
        """Open file dialog to select video."""
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "Select Video File",
            "",
            "Video Files (*.mp4 *.mkv *.avi *.mov *.webm *.flv *.wmv);;All Files (*)"
        )
        if file_path:
            self._load_video(file_path)

    def _load_video(self, file_path: str):
        """Load and display video information."""
        self.current_video_path = file_path
        self.video_path_edit.setText(file_path)

        # Get video info
        info = get_video_info(file_path)
        if info:
            duration = format_time(info.get('duration', 0))
            size = format_file_size(info.get('size', 0))
            video = info.get('video', {})
            audio = info.get('audio', {})

            info_text = (
                f"Duration: {duration} | "
                f"Resolution: {video.get('width', '?')}×{video.get('height', '?')} | "
                f"FPS: {video.get('fps', '?'):.0f} | "
                f"Size: {size} | "
                f"Audio: {audio.get('sample_rate', '?')} Hz, "
                f"{audio.get('channels', '?')} ch"
            )
            self.video_info_label.setText(info_text)
            self.video_info_label.setStyleSheet("color: #6bcb77;")
        else:
            self.video_info_label.setText("⚠️ Could not read video info")
            self.video_info_label.setStyleSheet("color: #ffd93d;")

        logger.info(f"Loaded video: {file_path}")

    def _browse_output(self):
        """Browse for output file path."""
        file_path, _ = QFileDialog.getSaveFileName(
            self,
            "Save Dubbed Video",
            "",
            "MP4 Video (*.mp4);;MKV Video (*.mkv);;All Files (*)"
        )
        if file_path:
            self.output_path_edit.setText(file_path)

    def _get_current_config(self) -> dict:
        """Get current settings as config dict."""
        config = load_config()

        # Update from UI
        whisper_models = ['tiny', 'base', 'small', 'medium', 'large-v2', 'large-v3']
        config['speech_recognition']['model'] = whisper_models[
            self.whisper_model_combo.currentIndex()
        ]
        config['speech_recognition']['beam_size'] = self.beam_size_spin.value()

        config['tts']['temperature'] = self.temp_spin.value()
        config['tts']['repetition_penalty'] = self.rep_penalty_spin.value()
        config['tts']['top_k'] = self.topk_spin.value()
        config['tts']['top_p'] = self.topp_spin.value()
        config['tts']['speed_adjustment'] = self.speed_adjust_check.isChecked()

        config['audio_mixing']['background_volume'] = self.bg_volume_slider.value() / 100.0
        config['audio_mixing']['voice_volume'] = self.voice_volume_slider.value() / 100.0

        quality_map = {0: 'low', 1: 'medium', 2: 'high', 3: 'ultra'}
        config['output']['quality'] = quality_map.get(
            self.quality_combo.currentIndex(), 'high'
        )

        engine_map = {0: 'argos', 1: 'deep-translator'}
        config['translation']['engine'] = engine_map.get(
            self.trans_engine_combo.currentIndex(), 'argos'
        )

        return config

    def _start_dubbing(self):
        """Start the dubbing process with proper model preloading."""
        if not self.current_video_path:
            QMessageBox.warning(
                self, "No Video",
                "Please select a video file first!"
            )
            return

        if not check_ffmpeg():
            QMessageBox.critical(
                self, "FFmpeg Not Found",
                "FFmpeg is required but not found!\n\n"
                "Please install FFmpeg:\n"
                "1. Download from https://ffmpeg.org/download.html\n"
                "2. Add ffmpeg to your system PATH\n"
                "3. Restart the application"
            )
            return

        # Get settings
        config = self._get_current_config()
        
        # Store settings for later use
        self._pending_target_language = self.target_lang_combo.currentData()
        self._pending_source_language = self.source_lang_combo.currentData()
        self._pending_output_path = self.output_path_edit.text() or None
        self._pending_generate_subs = self.subtitle_check.isChecked()

        # Update UI state
        self.start_btn.setEnabled(False)
        self.cancel_btn.setEnabled(True)
        self.progress_bar.setValue(0)
        self.progress_bar.setRange(0, 0)  # Indeterminate mode for loading
        self.progress_label.setText("🔄 Loading AI models (this may take 30-60 seconds on first run)...")

        # Create pipeline with current config
        self.pipeline = DubbingPipeline(config)

        # Start model loader thread
        self.model_loader = ModelLoaderThread(self.pipeline)
        self.model_loader.finished.connect(self._on_models_loaded)
        self.model_loader.error.connect(self._on_model_load_error)
        self.model_loader.progress.connect(self._on_model_load_progress)
        self.model_loader.start()

        logger.info("Started loading AI models...")

    def _on_model_load_progress(self, message: str):
        """Handle model loading progress updates."""
        self.progress_label.setText(f"🔄 {message}")
        logger.info(message)

    def _on_models_loaded(self):
        """Called when models are successfully loaded."""
        logger.info("All models loaded successfully!")
        self.progress_bar.setRange(0, 100)  # Back to determinate mode
        self.progress_bar.setValue(0)
        self.progress_label.setText("✅ Models loaded! Starting dubbing...")
        
        # Now start the actual dubbing process
        self._actually_start_dubbing()

    def _on_model_load_error(self, error_msg: str):
        """Handle model loading errors."""
        self.start_btn.setEnabled(True)
        self.cancel_btn.setEnabled(False)
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.progress_label.setText("❌ Failed to load AI models")

        QMessageBox.critical(
            self, "Model Loading Failed",
            f"Could not load AI models:\n\n{error_msg}\n\n"
            f"Suggestions:\n"
            f"• Try using a smaller Whisper model (Settings → tiny/base/small)\n"
            f"• Make sure you have enough RAM (8GB+ recommended)\n"
            f"• Check the Log tab for more details"
        )

    def _actually_start_dubbing(self):
        """Actually start the dubbing process after models are loaded."""
        # Start worker thread
        self.worker = DubbingWorker(
            pipeline=self.pipeline,
            video_path=self.current_video_path,
            target_language=self._pending_target_language,
            source_language=self._pending_source_language,
            output_path=self._pending_output_path,
            generate_subtitles=self._pending_generate_subs
        )

        self.worker.progress_updated.connect(self._on_progress)
        self.worker.status_updated.connect(self._on_status)
        self.worker.finished.connect(self._on_finished)
        self.worker.error.connect(self._on_error)

        self.worker.start()

        logger.info(f"Dubbing started: {self._pending_source_language} → {self._pending_target_language}")

    def _cancel_dubbing(self):
        """Cancel the dubbing process."""
        # Check if model is still loading
        if self.model_loader and self.model_loader.isRunning():
            reply = QMessageBox.question(
                self, "Cancel",
                "Model is still loading. Are you sure you want to cancel?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No
            )
            if reply == QMessageBox.StandardButton.Yes:
                self.model_loader.terminate()
                self.model_loader.wait(2000)
                self.start_btn.setEnabled(True)
                self.cancel_btn.setEnabled(False)
                self.progress_bar.setRange(0, 100)
                self.progress_bar.setValue(0)
                self.progress_label.setText("Cancelled")
            return

        # Check if dubbing is running
        if self.worker and self.worker.isRunning():
            reply = QMessageBox.question(
                self, "Cancel",
                "Dubbing is in progress. Are you sure you want to cancel?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No
            )

            if reply == QMessageBox.StandardButton.Yes:
                if self.pipeline:
                    self.pipeline.cancel()
                self.progress_label.setText("Cancelling...")

    def _on_progress(self, progress: float, message: str):
        """Handle progress updates."""
        self.progress_bar.setValue(int(progress))
        self.progress_label.setText(message)

    def _on_status(self, status: str):
        """Handle status updates."""
        self.statusBar().showMessage(status, 5000)

    def _on_finished(self, output_path: str):
        """Handle dubbing completion."""
        self.start_btn.setEnabled(True)
        self.cancel_btn.setEnabled(False)
        self.progress_bar.setValue(100)
        self.progress_label.setText(f"✅ Complete! Saved to: {output_path}")

        reply = QMessageBox.information(
            self, "Dubbing Complete! 🎉",
            f"Your dubbed video has been saved to:\n\n{output_path}\n\n"
            f"Would you like to open the output folder?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No
        )

        # Open output folder if requested
        if reply == QMessageBox.StandardButton.Yes:
            output_dir = os.path.dirname(output_path)
            if sys.platform == 'win32':
                os.startfile(output_dir)
            elif sys.platform == 'darwin':
                import subprocess
                subprocess.run(['open', output_dir])
            else:
                import subprocess
                subprocess.run(['xdg-open', output_dir])

    def _on_error(self, error_msg: str):
        """Handle errors."""
        self.start_btn.setEnabled(True)
        self.cancel_btn.setEnabled(False)
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.progress_label.setText(f"❌ Error: {error_msg}")

        QMessageBox.critical(
            self, "Dubbing Failed",
            f"An error occurred:\n\n{error_msg}\n\n"
            f"Check the Log tab for more details."
        )

    def _cleanup_temp(self):
        """Clean up temporary files."""
        if self.pipeline:
            self.pipeline.cleanup_temp()
            QMessageBox.information(
                self, "Cleanup",
                "Temporary files have been cleaned up."
            )
        else:
            QMessageBox.information(
                self, "Cleanup",
                "No temporary files to clean up."
            )

    def _show_system_info(self):
        """Show system information dialog."""
        info = get_system_info()

        msg = (
            f"═══ System Information ═══\n\n"
            f"CPU: {info['cpu']['cores']} cores, {info['cpu']['threads']} threads\n"
            f"CPU Usage: {info['cpu']['usage']}%\n\n"
            f"RAM: {info['ram']['total']:.1f} GB total, "
            f"{info['ram']['available']:.1f} GB available\n"
            f"RAM Usage: {info['ram']['usage']}%\n\n"
            f"GPU: {'✅ ' + info['gpu']['name'] if info['gpu']['available'] else '❌ Not available'}\n"
        )
        if info['gpu']['available']:
            msg += f"GPU Memory: {info['gpu']['memory']:.1f} GB\n"

        msg += f"\nFFmpeg: {'✅ Installed' if info['ffmpeg'] else '❌ Not found'}"

        QMessageBox.information(self, "System Information", msg)

    def _show_about(self):
        """Show about dialog."""
        QMessageBox.about(
            self, "About AI Video Dubber",
            "<h2>AI Video Dubber v1.0</h2>"
            "<p>Realistic AI-powered video dubbing with voice cloning</p>"
            "<p><b>Features:</b></p>"
            "<ul>"
            "<li>Voice cloning from original speakers (XTTS v2)</li>"
            "<li>Speech recognition (Whisper large-v3)</li>"
            "<li>Automatic source separation (Demucs)</li>"
            "<li>40+ language support</li>"
            "<li>Professional audio mixing</li>"
            "</ul>"
            "<p><b>100% Free & Open Source</b></p>"
            "<p>Built with: PyQt6, Coqui TTS, Whisper, Demucs, FFmpeg</p>"
        )

    def closeEvent(self, event):
        """Handle window close."""
        # Check if model loader is running
        if self.model_loader and self.model_loader.isRunning():
            reply = QMessageBox.question(
                self, "Quit",
                "Models are still loading. Are you sure you want to quit?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No
            )
            if reply == QMessageBox.StandardButton.No:
                event.ignore()
                return
            self.model_loader.terminate()
            self.model_loader.wait(2000)

        # Check if dubbing is running
        if self.worker and self.worker.isRunning():
            reply = QMessageBox.question(
                self, "Quit",
                "Dubbing is in progress. Are you sure you want to quit?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No
            )
            if reply == QMessageBox.StandardButton.No:
                event.ignore()
                return

            if self.pipeline:
                self.pipeline.cancel()
            self.worker.wait(3000)

        event.accept()