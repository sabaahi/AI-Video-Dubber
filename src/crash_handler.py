"""Crash handler - put this at the very top of your main entry point."""

import sys
import traceback
import os
from datetime import datetime

def setup_crash_handler():
    """Set up global exception handling to catch crashes."""
    
    # Set environment variables BEFORE importing torch/whisper
    os.environ['OMP_NUM_THREADS'] = '1'
    os.environ['MKL_NUM_THREADS'] = '1'
    os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'
    os.environ['PYTORCH_ENABLE_MPS_FALLBACK'] = '1'
    
    def exception_hook(exctype, value, tb):
        """Global exception handler."""
        error_msg = ''.join(traceback.format_exception(exctype, value, tb))
        
        # Write to crash log file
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
                f.write(f"CUDA available: {torch.cuda.is_available()}\n")
            except:
                f.write("PyTorch: Not available\n")
        
        # Print to console
        print("\n" + "=" * 50)
        print("CRASH DETECTED!")
        print("=" * 50)
        print(error_msg)
        print(f"\nCrash log saved to: {crash_file}")
        print("=" * 50)
        
        # Call default handler
        sys.__excepthook__(exctype, value, tb)
    
    sys.excepthook = exception_hook
    
    # Also catch unhandled exceptions in threads
    import threading
    original_init = threading.Thread.__init__
    
    def patched_init(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        original_run = self.run
        
        def patched_run(*args, **kwargs):
            try:
                original_run(*args, **kwargs)
            except Exception as e:
                exception_hook(type(e), e, e.__traceback__)
        
        self.run = patched_run
    
    threading.Thread.__init__ = patched_init

# Call this IMMEDIATELY
setup_crash_handler()