"""
Pre-download local commercial-license models for offline audio-worker execution:
  - faster-whisper (MIT) -> $AUDIO_MODELS_DIR/whisper
  - spaCy pl_core_news_sm & en_core_web_sm (MIT)
  - SpeechBrain ECAPA-TDNN (Apache 2.0) -> $AUDIO_MODELS_DIR/ecapa

Run during container image build or deployment provisioning:
    python -m audio_worker.download_models
"""

from __future__ import annotations

import logging
import os
import subprocess
import sys
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)


def download_all(models_dir: Path | None = None) -> None:
    root = models_dir or Path(os.getenv("AUDIO_MODELS_DIR", "/models/audio"))
    root.mkdir(parents=True, exist_ok=True)

    # 1. faster-whisper (MIT)
    whisper_size = os.getenv("WHISPER_MODEL_SIZE", "medium")
    whisper_dir = root / "whisper"
    whisper_dir.mkdir(parents=True, exist_ok=True)
    try:
        from faster_whisper import download_model  # type: ignore

        logger.info("Pobieranie modelu faster-whisper '%s' do %s...", whisper_size, whisper_dir)
        download_model(whisper_size, output_dir=str(whisper_dir / whisper_size))
    except Exception as exc:
        logger.warning("Pominięto pobieranie faster-whisper: %s", exc)

    # 2. spaCy Polish & English NER models (MIT)
    for spacy_model in ("pl_core_news_sm", "en_core_web_sm"):
        try:
            import spacy  # type: ignore

            if not spacy.util.is_package(spacy_model):
                logger.info("Pobieranie modelu spaCy '%s'...", spacy_model)
                subprocess.run(
                    [sys.executable, "-m", "spacy", "download", spacy_model],
                    check=True,
                )
        except Exception as exc:
            logger.warning("Pominięto pobieranie spaCy '%s': %s", spacy_model, exc)

    # 3. SpeechBrain ECAPA-TDNN (Apache 2.0)
    ecapa_dir = root / "ecapa"
    ecapa_dir.mkdir(parents=True, exist_ok=True)
    try:
        from speechbrain.inference.speaker import EncoderClassifier  # type: ignore

        logger.info("Pobieranie modelu SpeechBrain ECAPA-TDNN do %s...", ecapa_dir)
        EncoderClassifier.from_hparams(
            source="speechbrain/spkrec-ecapa-voxceleb",
            savedir=str(ecapa_dir),
            run_opts={"device": "cpu"},
        )
    except Exception as exc:
        logger.warning("Pominięto pobieranie SpeechBrain ECAPA-TDNN: %s", exc)


if __name__ == "__main__":
    download_all()
