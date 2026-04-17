from __future__ import annotations

import torch


class BertEncoderCache:
    def __init__(self, model_name: str, device: torch.device):
        self.model_name = model_name
        self.device = device
        self._tok = None
        self._model = None

    def encode(self, text: str) -> torch.Tensor:
        t = (text or "").strip()
        if not t:
            return torch.zeros(768)
        if self._model is None:
            from transformers import BertModel, BertTokenizer

            kw = {"local_files_only": False}
            self._tok = BertTokenizer.from_pretrained(self.model_name, **kw)
            self._model = BertModel.from_pretrained(self.model_name, **kw)
            self._model.eval()
            self._model.to(self.device)
        assert self._tok is not None and self._model is not None
        enc = self._tok(t, return_tensors="pt", truncation=True, max_length=128, padding=True)
        enc = {k: v.to(self.device) for k, v in enc.items()}
        with torch.inference_mode():
            out = self._model(**enc).last_hidden_state[:, 0, :].squeeze(0)
        return out.cpu()
