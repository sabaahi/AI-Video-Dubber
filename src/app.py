"""
Application entry point and configuration.
Alternative to main.py for modular architecture.
"""
import sys
import os

from src.utils import logger, load_config, setup_logging


class Application:
    """Main application class."""

    def __init__(self, config_path: str = "config.yaml"):
        """Initialize application."""
        self.config = load_config(config_path)
        setup_logging(self.config.get('general', {}).get('log_level', 'INFO'))
        logger.info("Application initialized")

    def run_cli(self):
        """Run in CLI mode (no GUI)."""
        from src.pipeline import DubbingPipeline
        
        logger.info("Starting CLI mode")
        
        # Example CLI implementation
        import argparse
        
        parser = argparse.ArgumentParser(description='AI Video Dubber CLI')
        parser.add_argument('input', help='Input video file')
        parser.add_argument('--target-lang', '-t', required=True, help='Target language code')
        parser.add_argument('--source-lang', '-s', help='Source language code (auto-detect if not specified)')
        parser.add_argument('--output', '-o', help='Output video file')
        parser.add_argument('--no-subtitles', action='store_true', help='Don\'t generate subtitles')
        
        args = parser.parse_args()
        
        pipeline = DubbingPipeline(self.config)
        
        try:
            result = pipeline.dub_video(
                video_path=args.input,
                target_language=args.target_lang,
                source_language=args.source_lang,
                output_path=args.output,
                generate_subtitles=not args.no_subtitles
            )
            
            logger.info(f"Success! Output: {result}")
            return 0
            
        except Exception as e:
            logger.error(f"Failed: {e}")
            return 1

    def run_gui(self):
        """Run in GUI mode."""
        from PyQt6.QtWidgets import QApplication
        from ui.main_window import MainWindow
        
        app = QApplication(sys.argv)
        app.setApplicationName("AI Video Dubber")
        
        window = MainWindow()
        window.show()
        
        return app.exec()


def main():
    """Main entry point."""
    app = Application()
    
    # Check if running in CLI mode
    if len(sys.argv) > 1:
        return app.run_cli()
    else:
        return app.run_gui()


if __name__ == '__main__':
    sys.exit(main())