"""
stt.py — Local Speech-to-Text via Faster-Whisper.

This version runs 100% locally on your CPU.
It uses Faster-Whisper, an optimized CTranslate2 implementation of OpenAI's Whisper.
"""

import os
import tempfile
import logging
from pathlib import Path

# Set up logging to avoid cluttering Streamlit UI but see progress in terminal
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ── Constants ──────────────────────────────────────────────────────────────────

# Models: 'tiny', 'base', 'small', 'medium', 'large-v3'
# 'base' is ~150MB and fast on CPU with good accuracy.
# 'tiny' is ~75MB and extremely fast.
WHISPER_MODEL_SIZE = "base"
WHISPER_DEVICE = "cpu"  # Force CPU since no NVIDIA GPU is available
WHISPER_COMPUTE_TYPE = "int8"  # int8 is fastest on CPU

# Global model instance for caching (lazy loading)
_model = None


def _get_model():
    """Lazy load the Whisper model to avoid overhead if only typing text."""
    global _model
    if _model is None:
        try:
            from faster_whisper import WhisperModel
            logger.info(f"Loading Whisper model '{WHISPER_MODEL_SIZE}' on {WHISPER_DEVICE}...")
            _model = WhisperModel(
                WHISPER_MODEL_SIZE, 
                device=WHISPER_DEVICE, 
                compute_type=WHISPER_COMPUTE_TYPE
            )
            logger.info("Model loaded successfully.")
        except ImportError:
            raise ImportError(
                "faster-whisper package not installed. Run: pip install faster-whisper"
            )
        except Exception as e:
            raise RuntimeError(f"Error loading local Whisper model: {e}")
    return _model


# ── Public API ─────────────────────────────────────────────────────────────────

def transcribe(audio_bytes: bytes, filename: str = "audio.wav", api_key: str | None = None) -> str:
    """
    Transcribe audio bytes to text locally using Faster-Whisper.

    Parameters
    ----------
    audio_bytes : raw audio content (wav, mp3, webm, etc.)
    filename    : original filename (used to infer suffix)
    api_key     : (Deprecated/Ignored) Kept for signature compatibility.

    Returns
    -------
    Transcribed text string.
    """
    if not audio_bytes:
        raise ValueError("Audio input is empty. Please record or upload audio first.")

    model = _get_model()
    
    # Define audio format
    suffix = Path(filename).suffix.lower() or ".wav"
    
    try:
        # Faster-whisper needs a file path or a binary stream.
        # We'll use a temp file to ensure broad compatibility with audio formats.
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
            tmp.write(audio_bytes)
            tmp_path = tmp.name

        logger.info(f"Transcribing audio file: {tmp_path}")
        
        # Transcribe
        segments, info = model.transcribe(tmp_path, beam_size=5)
        
        # segments is a generator, we need to collect the text
        text_parts = []
        for segment in segments:
            text_parts.append(segment.text)
            
        full_text = " ".join(text_parts).strip()

        if not full_text:
            raise ValueError(
                "Transcription returned empty text. "
                "The audio may be silent or too quiet."
            )

        return full_text

    except Exception as exc:
        if isinstance(exc, ValueError):
            raise
        raise RuntimeError(f"Local STT error: {exc}") from exc

    finally:
        # Clean up temp file
        try:
            if os.path.exists(tmp_path):
                os.unlink(tmp_path)
        except Exception:
            pass
