from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


class TextExtractor:
    """
    ASR + OCR 文本提取器（懒加载）：
    - ASR: openai-whisper（对 wav 做语音转文字）
    - OCR: easyocr（对关键帧做文字识别）
    """

    def __init__(
        self,
        asr_model: str = "base",
        asr_language: str = "zh",
        use_gpu: bool = False,
        ocr_sample_step: int = 4,
    ):
        self.asr_model_name = asr_model
        self.asr_language = asr_language
        self.use_gpu = use_gpu
        self.ocr_sample_step = max(1, int(ocr_sample_step))
        self._whisper_model = None
        self._ocr_reader = None

    def _load_asr(self):
        if self._whisper_model is None:
            import whisper

            self._whisper_model = whisper.load_model(self.asr_model_name)
        return self._whisper_model

    def _load_ocr(self):
        if self._ocr_reader is None:
            import easyocr

            self._ocr_reader = easyocr.Reader(["ch_sim", "en"], gpu=self.use_gpu, verbose=False)
        return self._ocr_reader

    def asr_from_wav(self, wav_path: Path | None) -> str:
        if wav_path is None or not wav_path.exists():
            return ""
        try:
            model = self._load_asr()
            result = model.transcribe(str(wav_path), language=self.asr_language, fp16=False)
            txt = (result or {}).get("text", "")
            return txt.strip()
        except Exception:
            return ""

    def ocr_from_frames(self, frames: list[np.ndarray]) -> str:
        if not frames:
            return ""
        try:
            reader = self._load_ocr()
            texts: list[str] = []
            for i, bgr in enumerate(frames):
                if i % self.ocr_sample_step != 0:
                    continue
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                out = reader.readtext(rgb, detail=0, paragraph=True)
                if not out:
                    continue
                if isinstance(out, list):
                    texts.extend([str(x).strip() for x in out if str(x).strip()])
                else:
                    t = str(out).strip()
                    if t:
                        texts.append(t)
            # 去重并保序
            dedup = list(dict.fromkeys(texts))
            return " ".join(dedup).strip()
        except Exception:
            return ""

    def extract_text(self, wav_path: Path | None, frames: list[np.ndarray]) -> str:
        asr_text = self.asr_from_wav(wav_path)
        ocr_text = self.ocr_from_frames(frames)
        if asr_text and ocr_text:
            return f"{asr_text} [OCR] {ocr_text}"
        return asr_text or ocr_text or ""

