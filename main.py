"""
AI Video Dubber - Realistic AI-powered video dubbing with voice cloning
Open Source | Free | Windows Application
"""

# ═══════════════════════════════════════════════════════════
# CRASH HANDLER - MUST BE FIRST!
# ═══════════════════════════════════════════════════════════
import sys
import traceback
import os
from datetime import datetime

def setup_crash_handler():
    """Catch all crashes and log them."""
    def exception_hook(exctype, value, tb):
        error_msg = ''.join(traceback.format_exception(exctype, value, tb))
        
        # Write to file
        crash_file = f"crash_log_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"
        with open(crash_file, 'w', encoding='utf-8') as f:
            f.write(f"CRASH REPORT - {datetime.now()}\n")
            f.write("=" * 50 + "\n\n")
            f.write(error_msg)
            f.write("\n\nSystem Info:\n")
            f.write(f"Python: {sys.version}\n")
            try:
                import torch
                f.write(f"PyTorch: {torch.__version__}\n")
                f.write(f"CUDA: {torch.cuda.is_available()}\n")
            except:
                f.write("PyTorch: Not loaded\n")
        
        # Print to console
        print("\n" + "=" * 50)
        print("CRASH DETECTED!")
        print("=" * 50)
        print(error_msg)
        print(f"\nCrash log saved to: {crash_file}")
        print("=" * 50)
        
        # Keep console open
        input("\nPress Enter to exit...")
        
        # Call default handler
        sys.__excepthook__(exctype, value, tb)
    
    sys.excepthook = exception_hook

# Set up crash handler IMMEDIATELY
setup_crash_handler()

# ═══════════════════════════════════════════════════════════
# Environment setup
# ═══════════════════════════════════════════════════════════
import multiprocessing

# Set environment variables BEFORE any other imports
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'


def main():
    # Ensure proper multiprocessing on Windows
    multiprocessing.freeze_support()

    # Add project root to path
    project_root = os.path.dirname(os.path.abspath(__file__))
    sys.path.insert(0, project_root)

    print("=" * 50)
    print("AI Video Dubber - Starting...")
    print("=" * 50)

    try:
        from PyQt6.QtWidgets import QApplication
        from PyQt6.QtGui import QIcon
        from PyQt6.QtCore import Qt
        print("✓ PyQt6 imported successfully")
    except Exception as e:
        print(f"✗ Failed to import PyQt6: {e}")
        traceback.print_exc()
        input("Press Enter to exit...")
        return 1

    try:
        from ui.main_window import MainWindow
        print("✓ MainWindow imported successfully")
    except Exception as e:
        print(f"✗ Failed to import MainWindow: {e}")
        traceback.print_exc()
        input("Press Enter to exit...")
        return 1

    # High DPI support
    try:
        QApplication.setHighDpiScaleFactorRoundingPolicy(
            Qt.HighDpiScaleFactorRoundingPolicy.PassThrough
        )
    except:
        pass

    app = QApplication(sys.argv)
    app.setApplicationName("AI Video Dubber")
    app.setApplicationVersion("1.0.0")
    app.setOrganizationName("OpenSource AI Tools")

    # Load stylesheet with error handling
    style_path = os.path.join(project_root, "ui", "style.qss")
    if os.path.exists(style_path):
        try:
            with open(style_path, "r", encoding="utf-8") as f:
                stylesheet = f.read()
                app.setStyleSheet(stylesheet)
                print(f"✓ Loaded stylesheet: {style_path}")
        except Exception as e:
            print(f"⚠ Warning: Could not load stylesheet: {e}")
            # Apply a minimal dark theme as fallback
            app.setStyleSheet("""
                QMainWindow, QWidget {
                    background-color: #1a1a2e;
                    color: #eaeaea;
                }
                QPushButton {
                    background-color: #e94560;
                    color: white;
                    border: none;
                    border-radius: 6px;
                    padding: 10px 24px;
                }
                QPushButton:hover {
                    background-color: #ff6b6b;
                }
            """)
    else:
        print(f"⚠ Warning: Stylesheet not found at: {style_path}")
        # Apply fallback stylesheet
        app.setStyleSheet("""
            QMainWindow, QWidget {
                background-color: #1a1a2e;
                color: #eaeaea;
            }
            QPushButton {
                background-color: #e94560;
                color: white;
                border: none;
                border-radius: 6px;
                padding: 10px 24px;
            }
            QPushButton:hover {
                background-color: #ff6b6b;
            }
        """)

    # Set icon if available
    icon_path = os.path.join(project_root, "ui", "resources", "icon.png")
    if os.path.exists(icon_path):
        try:
            app.setWindowIcon(QIcon(icon_path))
            print(f"✓ Loaded icon: {icon_path}")
        except Exception as e:
            print(f"⚠ Warning: Could not load icon: {e}")

    # Create and show main window
    try:
        print("Creating main window...")
        window = MainWindow()
        print("✓ Main window created")
        window.show()
        print("✓ Main window shown")
        print("=" * 50)
        print("Application ready!")
        print("=" * 50)
    except Exception as e:
        print(f"✗ Error creating main window: {e}")
        traceback.print_exc()
        input("Press Enter to exit...")
        return 1

    return app.exec()


if __name__ == "__main__":
    sys.exit(main())