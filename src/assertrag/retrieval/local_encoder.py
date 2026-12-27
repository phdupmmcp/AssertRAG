"""Local encoder for setting B: nvidia/NV-Embed-v2 on GPU, loaded once per process.

Documents are encoded without instruction; questions with HippoRAG 2's query instruction.
Use:    embed(texts, is_query=False)
Output: L2-normalized vectors (4096 dimensions)
"""
from __future__ import annotations

import os
import threading
import numpy as np

# set before importing torch, to avoid memory fragmentation on the GPU
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

MODEL = "nvidia/NV-Embed-v2"
DIM = 4096
BATCH = int(os.environ.get("NVEMBED_BATCH", "8"))          # the model takes about 16 GB in fp16: small batches
MAX_LEN = int(os.environ.get("NVEMBED_MAX_LEN", "512"))
QUERY_INSTRUCTION = ("Instruct: Given a question, retrieve relevant documents that best answer "
                        "the question.\nQuery: ")
_model_id = None
_mutex = threading.Lock()


def _load():
    global _model_id
    with _mutex:
        if _model_id is None:
            import torch
            from transformers import AutoModel
            m = AutoModel.from_pretrained(MODEL, trust_remote_code=True,
                                          torch_dtype=torch.float16, device_map="auto")
            m.eval()
            _model_id = m
    return _model_id


def embed(text_list: list[str], is_query: bool = False, batch: int | None = None,
            max_length: int | None = None) -> np.ndarray:
    """Return an (n, 4096) float32 matrix; on GPU memory error, retry with half the batch."""
    import torch
    m = _load()
    batch = batch or BATCH
    max_length = max_length or MAX_LEN
    text_list = [t if isinstance(t, str) and t.strip() else "-" for t in text_list]
    output = []
    i = 0
    while i < len(text_list):
        try:
            with torch.no_grad():
                e = m.encode(text_list[i:i + batch], instruction=QUERY_INSTRUCTION if is_query else "",
                             max_length=max_length)
        except torch.OutOfMemoryError:
            torch.cuda.empty_cache()
            if batch == 1:
                raise
            batch = max(1, batch // 2)
            continue
        output.append(torch.nn.functional.normalize(e.float(), p=2, dim=1).cpu().numpy().astype(np.float32))
        i += min(batch, len(text_list) - i)
    return np.concatenate(output) if output else np.zeros((0, DIM), dtype=np.float32)
