"""
Saudade v4 — PARALLEL streaming tokenization (drop-in for prepare_data.py).

Differences from prepare_data.py:
  * tokenizes chunks on all CPU cores (multiprocessing) instead of one thread
  * --data accepts several files / globs (e.g. the data_part_*.txt shards made by
    MicroCorpus-Builder), tokenized in the order given
  * chunks are cut at line boundaries, so no word is split across two chunks
  * train/val split is done by truncating the temp file (no second full copy on disk)

Output is identical in format: train.bin, val.bin, data_manifest.json.

    python prepare_data_fast.py --data "/kaggle/input/my-books/data_part_*.txt"
"""

import argparse
import glob
import json
import os
import time
from collections import deque
from multiprocessing import Pool, cpu_count

import numpy as np
import sentencepiece as spm

from config import CONFIG, TRAIN_CONFIG
from utils import dataset_fingerprint

CHUNK_CHARS = 4 * 1024 * 1024

_sp = None
_dtype = None


def _init_worker(tokenizer_path, dtype_name):
    global _sp, _dtype
    _sp = spm.SentencePieceProcessor(model_file=tokenizer_path)
    _dtype = np.dtype(dtype_name)


def _encode(text):
    return np.asarray(_sp.encode(text, out_type=int), dtype=_dtype)


def expand_paths(patterns):
    paths = []
    for pat in patterns:
        hits = sorted(glob.glob(pat)) if any(c in pat for c in "*?[") else [pat]
        paths.extend(hits)
    return paths


def iter_chunks(paths):
    for path in paths:
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            while True:
                text = f.read(CHUNK_CHARS)
                if not text:
                    break
                if not text.endswith("\n"):
                    text += f.readline()            # finish the current line
                yield text


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", nargs="+", default=["data.txt"], help="files or globs")
    ap.add_argument("--tokenizer", default="tokenizer.model")
    ap.add_argument("--train-out", default=TRAIN_CONFIG["train_bin"])
    ap.add_argument("--val-out", default=TRAIN_CONFIG["val_bin"])
    ap.add_argument("--val-split", type=float, default=TRAIN_CONFIG["val_split"])
    ap.add_argument("--workers", type=int, default=max(1, cpu_count()))
    args = ap.parse_args()

    paths = expand_paths(args.data)
    missing = [p for p in paths if not os.path.exists(p)]
    if not paths or missing:
        raise FileNotFoundError(f"Dataset file(s) not found: {missing or args.data}")
    if not os.path.exists(args.tokenizer):
        raise FileNotFoundError(f"Tokenizer not found: {args.tokenizer}")

    sp = spm.SentencePieceProcessor(model_file=args.tokenizer)
    vocab_size = sp.get_piece_size()
    if vocab_size != CONFIG["vocab_size"]:
        raise ValueError(f"tokenizer vocab_size={vocab_size} does not match "
                         f"CONFIG['vocab_size']={CONFIG['vocab_size']}.")
    dtype = np.uint16 if vocab_size <= 65536 else np.uint32
    total_bytes = sum(os.path.getsize(p) for p in paths)

    print("=" * 70)
    print("SAUDADE V4 — PARALLEL DATASET TOKENIZATION")
    print("=" * 70)
    print(f"Files     : {len(paths)}  ({total_bytes / 1024**2:,.1f} MB total)")
    print(f"Tokenizer : {args.tokenizer}  (vocab={vocab_size:,}, dtype={dtype.__name__})")
    print(f"Workers   : {args.workers}")

    tmp_path = args.train_out + ".tmp"
    total_tokens = total_chars = n_chunks = 0
    t0 = time.time()
    max_pending = args.workers * 2                  # bounded queue => bounded RAM

    with Pool(args.workers, initializer=_init_worker, initargs=(args.tokenizer, dtype.__name__)) as pool, \
         open(tmp_path, "wb") as dst:
        pending = deque()

        def drain_one():
            nonlocal total_tokens
            arr = pending.popleft()[1].get()
            arr.tofile(dst)
            total_tokens += len(arr)

        for text in iter_chunks(paths):
            total_chars += len(text)
            n_chunks += 1
            pending.append((n_chunks, pool.apply_async(_encode, (text,))))
            if len(pending) >= max_pending:
                drain_one()
                if n_chunks % 20 == 0:
                    rate = total_chars / 1e6 / max(time.time() - t0, 1e-9)
                    print(f"Chunks {n_chunks:6d} | chars {total_chars:13,d} | tokens {total_tokens:13,d} "
                          f"| {rate:.1f} MB/s")
        while pending:
            drain_one()

    print(f"\nTokenization complete: {total_tokens:,} tokens from {total_chars:,} chars "
          f"in {time.time() - t0:.0f}s")

    # split without a second full copy: val = tail (read into RAM), train = truncated temp file
    itemsize = np.dtype(dtype).itemsize
    split_idx = int(total_tokens * (1 - args.val_split))
    all_tokens = np.memmap(tmp_path, dtype=dtype, mode="r")
    np.array(all_tokens[split_idx:]).tofile(args.val_out)
    del all_tokens
    os.truncate(tmp_path, split_idx * itemsize)
    os.replace(tmp_path, args.train_out)

    manifest = {
        "vocab_size": vocab_size, "dtype": dtype.__name__,
        "total_tokens": int(total_tokens), "train_tokens": int(split_idx),
        "val_tokens": int(total_tokens - split_idx), "val_split": args.val_split,
        "source_data": [os.path.abspath(p) for p in paths],
        "tokenizer": os.path.abspath(args.tokenizer),
        "dataset_fingerprint": dataset_fingerprint(paths[0]),
    }
    with open("data_manifest.json", "w") as f:
        json.dump(manifest, f, indent=2)

    print("=" * 70)
    print("DATASET PREPARATION COMPLETE")
    print("=" * 70)
    print(f"Train file : {args.train_out}  ({split_idx:,} tokens, "
          f"{os.path.getsize(args.train_out) / 1024**2:.1f} MB)")
    print(f"Val file   : {args.val_out}  ({total_tokens - split_idx:,} tokens, "
          f"{os.path.getsize(args.val_out) / 1024**2:.1f} MB)")
    print("=" * 70)


if __name__ == "__main__":
    main()
