"""FLAME-MoE training routing traces (Hugging Face dataset CMU-FLAME/FLAME-MoE-Traces).

Per model, checkpoint and MoE layer there is one parquet file with one row per
token: the top-6 routed experts (ids 0-63; the 2 shared experts are not logged).
Every checkpoint routes the same 52,428,800-token stream, i.e. 25,600 training
sequences of 2,048 tokens in a fixed order. Files are read partially: one row
group holds 1,048,576 tokens (512 sequences), and only the expert-id column is
fetched (about 5 MB per row group).
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

import numpy as np

REPO = "datasets/CMU-FLAME/FLAME-MoE-Traces"
N_EXPERTS = 64
TOP_K = 6
SEQ_LEN = 2048
ROWS_PER_GROUP = 1_048_576


@dataclass(frozen=True)
class FlameModel:
    key: str
    folder: str
    active_total: str
    layers: tuple[int, ...]  # MoE layer numbers (layer 1 is dense)
    iters: tuple[int, ...]   # captured training iterations; the last one is the final checkpoint


MODELS: dict[str, FlameModel] = {
    m.key: m
    for m in [
        FlameModel("flame-290m", "flame-moe-290m", "290M / 1.3B", tuple(range(2, 10)),
                   (540, 1080, 1620, 2160, 2700, 3240, 3780, 4320, 4860, 5400, 5473)),
        FlameModel("flame-721m", "flame-moe-721m", "721M / 3.8B", tuple(range(2, 13)),
                   (880, 1760, 2640, 3520, 4400, 5280, 6160, 7040, 7920, 8800, 8815)),
        FlameModel("flame-1.7b", "flame-moe-1.7b", "1.7B / 10.3B", tuple(range(2, 19)),
                   (1100, 2200, 3300, 4400, 5500, 6600, 7700, 8800, 9900, 11000, 11029)),
    ]
}


def remote_path(model: FlameModel, it: int, layer: int) -> str:
    return f"{REPO}/{model.folder}/actives/iter_{it:04d}/layer_{layer:02d}.parquet"


def cache_path(root: Path, model: FlameModel, it: int, layer: int, row_group: int) -> Path:
    return root / model.key / f"iter_{it:04d}" / f"layer_{layer:02d}_rg{row_group}.npy"


def fetch_one(model: FlameModel, it: int, layer: int, row_group: int, root: Path) -> Path:
    """Expert ids [1,048,576, 6] (uint8) of one row group, cached as .npy."""
    dest = cache_path(root, model, it, layer, row_group)
    if dest.exists():
        return dest
    import pyarrow.parquet as pq
    from huggingface_hub import HfFileSystem

    with HfFileSystem().open(remote_path(model, it, layer), "rb", block_size=8 << 20) as f:
        table = pq.ParquetFile(f).read_row_group(row_group, columns=["indices"])
    col = table.column("indices").combine_chunks()
    ids = np.asarray(col.flatten())
    if ids.size != len(col) * TOP_K or ids.min() < 0 or ids.max() >= N_EXPERTS:
        raise ValueError(f"unexpected expert ids in {remote_path(model, it, layer)}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".tmp.npy")
    np.save(tmp, ids.astype(np.uint8).reshape(-1, TOP_K))
    tmp.replace(dest)
    return dest


def fetch(models: list[str], root: Path, row_group: int = 0, workers: int = 8) -> None:
    jobs = [(MODELS[k], it, layer) for k in models for it in MODELS[k].iters for layer in MODELS[k].layers]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(fetch_one, m, it, layer, row_group, root) for m, it, layer in jobs]
        for i, fut in enumerate(as_completed(futures), 1):
            fut.result()
            if i % 25 == 0 or i == len(futures):
                print(f"  {i}/{len(futures)} layer files", flush=True)


def load_checkpoint(model: FlameModel, it: int, root: Path, row_group: int = 0) -> np.ndarray:
    """Expert ids [n_layers, 1,048,576, 6] of one checkpoint."""
    return np.stack([np.load(cache_path(root, model, it, layer, row_group)) for layer in model.layers])
