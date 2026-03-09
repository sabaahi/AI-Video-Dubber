"""Translation module with Seamless M4T (GPU-optimized)."""

import os
from typing import List, Dict, Optional

from src.utils import logger


class Translator:
    """Translate text between languages."""

    LANGUAGE_NAMES = {
        'en': 'English', 'es': 'Spanish', 'fr': 'French', 'de': 'German',
        'it': 'Italian', 'pt': 'Portuguese', 'ru': 'Russian', 'ja': 'Japanese',
        'ko': 'Korean', 'zh': 'Chinese', 'ar': 'Arabic', 'hi': 'Hindi',
        'tr': 'Turkish', 'pl': 'Polish', 'nl': 'Dutch', 'sv': 'Swedish',
        'da': 'Danish', 'fi': 'Finnish', 'no': 'Norwegian', 'cs': 'Czech',
        'el': 'Greek', 'he': 'Hebrew', 'hu': 'Hungarian', 'id': 'Indonesian',
        'ms': 'Malay', 'th': 'Thai', 'vi': 'Vietnamese', 'uk': 'Ukrainian',
        'ro': 'Romanian', 'bg': 'Bulgarian', 'hr': 'Croatian', 'sk': 'Slovak',
        'sl': 'Slovenian', 'et': 'Estonian', 'lv': 'Latvian', 'lt': 'Lithuanian',
        'bn': 'Bengali', 'ta': 'Tamil', 'te': 'Telugu', 'ur': 'Urdu',
    }

    # Seamless M4T v2 language codes
    SEAMLESS_CODES = {
        'en': 'eng', 'es': 'spa', 'fr': 'fra', 'de': 'deu', 'it': 'ita',
        'pt': 'por', 'ru': 'rus', 'ja': 'jpn', 'ko': 'kor', 'zh': 'cmn',
        'ar': 'arb', 'hi': 'hin', 'tr': 'tur', 'pl': 'pol', 'nl': 'nld',
        'cs': 'ces', 'he': 'heb', 'hu': 'hun', 'id': 'ind', 'th': 'tha',
        'vi': 'vie', 'uk': 'ukr', 'ro': 'ron', 'bn': 'ben', 'ta': 'tam',
        'te': 'tel', 'ur': 'urd', 'sv': 'swe', 'da': 'dan', 'fi': 'fin',
        'no': 'nob', 'el': 'ell'
    }

    def __init__(self, config: dict):
        self.config = config
        trans_config = config.get('translation', {})
        self.engine = trans_config.get('engine', 'seamless')
        self.target_language = trans_config.get('target_language', 'en')
        self._seamless_model = None
        self._seamless_processor = None

    def get_supported_languages(self) -> Dict[str, str]:
        """Return supported language codes and names."""
        return self.LANGUAGE_NAMES.copy()

    def translate_segments(
        self,
        segments: List[Dict],
        source_language: str,
        target_language: Optional[str] = None
    ) -> List[Dict]:
        """Translate all segments."""
        target = target_language or self.target_language

        if source_language == target:
            logger.info("Source and target languages are the same, skipping translation")
            for seg in segments:
                seg['translated_text'] = seg['text']
            return segments

        logger.info(f"Translating from {source_language} to {target}")
        print(f"[DEBUG] Translating {len(segments)} segments: {source_language} → {target}")

        # Try Seamless M4T (best quality on GPU)
        try:
            return self._translate_seamless(segments, source_language, target)
        except Exception as e:
            logger.warning(f"Seamless M4T failed: {e}")
            print(f"[DEBUG] Seamless M4T failed: {e}")
            import traceback
            traceback.print_exc()

        # Fallback to Google Translate
        logger.info("Using Google Translate as fallback")
        return self._translate_deep(segments, source_language, target)

    def _translate_seamless(
        self, segments: List[Dict], source: str, target: str
    ) -> List[Dict]:
        """Translate using Seamless M4T v2 (GPU-accelerated)."""
        print(f"[DEBUG] Using Seamless M4T v2: {source} → {target}")
        
        source_code = self.SEAMLESS_CODES.get(source, 'eng')
        target_code = self.SEAMLESS_CODES.get(target, 'eng')
        
        print(f"[DEBUG] Seamless codes: {source_code} → {target_code}")

        # Load model if not loaded
        if self._seamless_model is None or self._seamless_processor is None:
            print("[DEBUG] Loading Seamless M4T v2 model...")
            logger.info("Loading Seamless M4T v2 model...")
            
            from transformers import AutoProcessor, SeamlessM4Tv2Model
            import torch
            
            device = "cuda" if torch.cuda.is_available() else "cpu"
            print(f"[DEBUG] Seamless will use: {device}")
            
            try:
                self._seamless_processor = AutoProcessor.from_pretrained(
                    "facebook/seamless-m4t-v2-large"
                )
                
                self._seamless_model = SeamlessM4Tv2Model.from_pretrained(
                    "facebook/seamless-m4t-v2-large"
                )
                
                # Move to GPU
                if device == "cuda":
                    print("[DEBUG] Moving Seamless M4T to GPU...")
                    self._seamless_model = self._seamless_model.to(device)
                    print("[DEBUG] ✓ Seamless M4T on GPU!")
                
                logger.info(f"Seamless M4T v2 loaded successfully on {device}")
                print(f"[DEBUG] ✓ Seamless M4T v2 loaded on {device}!")
                
            except Exception as e:
                print(f"[DEBUG] ✗ Failed to load Seamless M4T: {e}")
                raise

        # Get device
        import torch
        device = next(self._seamless_model.parameters()).device
        
        # Translate segments
        for i, seg in enumerate(segments):
            original_text = seg['text'].strip()
            
            if not original_text:
                seg['translated_text'] = ''
                seg['original_text'] = ''
                continue
            
            try:
                # Process for translation
                text_inputs = self._seamless_processor(
                    text=original_text,
                    src_lang=source_code,
                    return_tensors="pt"
                )
                
                # Move to GPU
                text_inputs = {k: v.to(device) for k, v in text_inputs.items()}
                
                # Generate translation
                with torch.no_grad():
                    output_tokens = self._seamless_model.generate(
                        **text_inputs,
                        tgt_lang=target_code,
                        generate_speech=False
                    )
                
                # Decode
                translated_text = self._seamless_processor.decode(
                    output_tokens[0].tolist()[0],
                    skip_special_tokens=True
                )
                
                seg['translated_text'] = translated_text
                seg['original_text'] = original_text
                
                if (i + 1) % 5 == 0 or i == 0:
                    print(f"[DEBUG] Segment {i+1}/{len(segments)} ({device}):")
                    print(f"  Original: '{original_text[:50]}...'")
                    print(f"  Translated: '{translated_text[:50]}...'")
                
            except Exception as e:
                logger.warning(f"Translation failed for segment {i}: {e}")
                print(f"[DEBUG] ✗ Segment {i} failed: {e}")
                seg['translated_text'] = original_text
                seg['original_text'] = original_text

            if (i + 1) % 10 == 0:
                logger.info(f"Translated {i + 1}/{len(segments)} segments")

        logger.info(f"✓ Seamless M4T translation complete: {len(segments)} segments")
        print(f"[DEBUG] ✓ Seamless M4T translation complete!")
        return segments

    def _translate_deep(
        self, segments: List[Dict], source: str, target: str
    ) -> List[Dict]:
        """Translate using Google Translate (fallback)."""
        print(f"[DEBUG] Using Google Translate: {source} → {target}")
        
        try:
            from deep_translator import GoogleTranslator

            translator = GoogleTranslator(source=source, target=target)

            for i, seg in enumerate(segments):
                try:
                    original_text = seg['text'].strip()
                    
                    if not original_text:
                        seg['translated_text'] = ''
                        continue
                    
                    translated = translator.translate(original_text)
                    seg['translated_text'] = translated or original_text
                    seg['original_text'] = original_text

                except Exception as e:
                    logger.warning(f"Translation failed for segment {i}: {e}")
                    seg['translated_text'] = seg['text']
                    seg['original_text'] = seg['text']

            return segments

        except ImportError:
            logger.error("No translation engine available!")
            for seg in segments:
                seg['translated_text'] = seg['text']
                seg['original_text'] = seg['text']
            return segments

    def cleanup(self):
        """Clean up model resources."""
        if self._seamless_model is not None:
            del self._seamless_model
            del self._seamless_processor
            self._seamless_model = None
            self._seamless_processor = None
            
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            
            logger.info("Translation model resources released")