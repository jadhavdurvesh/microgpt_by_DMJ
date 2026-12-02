"""
Saudade v4 — FAST trainer (drop-in companion to train.py).

Why this exists: train.py is correct but leaves most of a Kaggle T4 GPU idle.
This script keeps the same model.py / config.py / checkpoint format (generate.py
and evaluate.py work unchanged) and fixes the throughput problems:

  * precision auto-pick: fp16 + GradScaler on T4/V100/P100 (no bf16 hardware —
    bf16 autocast on a T4 is emulated and very slow), bf16 on Ampere and newer
  * DistributedDataParallel (torchrun) instead of nn.DataParallel
  * torch.compile with a safe fallback to eager if compilation fails
  * fused AdamW, TF32/cudnn autotune, no per-micro-step .item() GPU syncs
  * background prefetch thread with pinned memory for batches
  * TIME BUDGET: --time-budget-min 50 makes the cosine LR schedule follow wall
    clock, so training ends on time with a fully decayed LR (rank-synchronised)
  * --batch-size auto : probes the largest micro-batch that fits in GPU memory
  * rotating checkpoints (checkpoint_last.pt + checkpoint_best.pt) — train.py's
    full checkpoint every 1000 steps (~300 MB each) can fill Kaggle's 20 GB disk
  * auto-resume, tokens/s + MFU logging, --benchmark mode (no files written)

Usage (2 GPUs, ~50 min budget):
    torchrun --standalone --nproc_per_node=2 train_fast.py --time-budget-min 50
Single GPU / CPU:
    python train_fast.py --time-budget-min 50
Measure speed first (about a minute, writes nothing):
    torchrun --standalone --nproc_per_node=2 train_fast.py --benchmark
"""

import argparse
import contextlib
import json
import math
import os
import queue
import threading
import time

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
import sentencepiece as spm

from config import CONFIG, TRAIN_CONFIG
from model import SaudadeV4
from utils import get_git_commit, dataset_fingerprint, save_experiment_snapshot

# dense fp16/bf16 tensor-core peak, TFLOPs (only used to print an MFU estimate)
PEAK_TFLOPS = [("H100", 989), ("A100", 312), ("V100", 125), ("A10", 125),
               ("L4", 121), ("T4", 65), ("P100", 18.7)]


# --------------------------------------------------------------------------- utils
class Logger:
    def __init__(self, path, enabled):
        self.enabled = enabled
        self.f = open(path, "a", encoding="utf-8") if enabled else None

    def log(self, msg=""):
        if self.enabled:
            print(msg, flush=True)
            self.f.write(msg + "\n")
            self.f.flush()


def setup_dist():
    is_dist = int(os.environ.get("RANK", -1)) != -1
    if is_dist:
        use_cuda = torch.cuda.is_available()
        dist.init_process_group(backend="nccl" if use_cuda else "gloo")
        rank, world = dist.get_rank(), dist.get_world_size()
        local_rank = int(os.environ.get("LOCAL_RANK", 0))
        device = f"cuda:{local_rank}" if use_cuda else "cpu"
        if use_cuda:
            torch.cuda.set_device(device)
    else:
        rank, world, local_rank = 0, 1, 0
        device = "cuda:0" if torch.cuda.is_available() else "cpu"
        if device.startswith("cuda"):
            torch.cuda.set_device(device)
    return is_dist, rank, world, local_rank, device


def resolve_precision(choice, device):
    """Return (autocast dtype or None, use_grad_scaler)."""
    if not device.startswith("cuda") or choice == "fp32":
        return None, False
    if choice == "bf16":
        return torch.bfloat16, False
    if choice == "fp16":
        return torch.float16, True
    major, _ = torch.cuda.get_device_capability(device)
    if major >= 8:
        return torch.bfloat16, False
    return torch.float16, True        # T4 / V100 / P100: fp16 is the fast path


def make_scaler(enabled):
    try:
        return torch.amp.GradScaler("cuda", enabled=enabled)
    except TypeError:
        return torch.cuda.amp.GradScaler(enabled=enabled)


def peak_tflops(device):
    if not device.startswith("cuda"):
        return None
    name = torch.cuda.get_device_name(device)
    for key, val in PEAK_TFLOPS:
        if key in name:
            return val
    return None


# --------------------------------------------------------------------------- data
class TokenData:
    """Memory-mapped token stream (same train.bin / val.bin as train.py)."""

    def __init__(self, path, dtype):
        if not os.path.exists(path):
            raise FileNotFoundError(f"{path} not found. Run prepare_data(_fast).py first.")
        self.data = np.memmap(path, dtype=dtype, mode="r")

    def __len__(self):
        return len(self.data)

    def sample(self, rng, block, batch):
        ix = rng.integers(0, len(self.data) - block - 1, size=batch)
        idx = ix[:, None] + np.arange(block + 1)[None, :]       # one vectorised gather
        chunk = np.asarray(self.data[idx]).astype(np.int64)
        return (torch.from_numpy(np.ascontiguousarray(chunk[:, :-1])),
                torch.from_numpy(np.ascontiguousarray(chunk[:, 1:])))


class Prefetcher:
    """Builds batches on a background thread (pinned memory) so the GPU never waits on numpy."""

    def __init__(self, ds, block, batch, device, seed, depth=4):
        self.ds, self.block, self.batch, self.device = ds, block, batch, device
        self.cuda = device.startswith("cuda")
        self.rng = np.random.default_rng(seed)
        self.q = queue.Queue(maxsize=depth)
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        try:
            if self.cuda:
                torch.cuda.set_device(self.device)      # keep pinned allocs on OUR gpu
            while True:
                x, y = self.ds.sample(self.rng, self.block, self.batch)
                if self.cuda:
                    x, y = x.pin_memory(), y.pin_memory()
                self.q.put((x, y))
        except BaseException as exc:                    # surface errors instead of hanging
            self.q.put(exc)

    def next(self):
        item = self.q.get()
        if isinstance(item, BaseException):
            raise item
        x, y = item
        return x.to(self.device, non_blocking=True), y.to(self.device, non_blocking=True)


# --------------------------------------------------------------------------- schedule / eval / sampling
def lr_at(step, progress, warmup, total_steps, max_lr, min_lr):
    if step < warmup:
        return max_lr * (step + 1) / warmup
    pw = min(warmup / max(total_steps, 1), 0.5)
    q = min(max((progress - pw) / max(1e-9, 1.0 - pw), 0.0), 1.0)
    return min_lr + 0.5 * (1.0 + math.cos(math.pi * q)) * (max_lr - min_lr)


def make_optimizer(model, weight_decay, lr, beta2, use_fused):
    decay = [p for p in model.parameters() if p.requires_grad and p.dim() >= 2]
    no_decay = [p for p in model.parameters() if p.requires_grad and p.dim() < 2]
    groups = [{"params": decay, "weight_decay": weight_decay},
              {"params": no_decay, "weight_decay": 0.0}]
    kwargs = dict(lr=lr, betas=(0.9, beta2))
    if use_fused:
        try:
            return torch.optim.AdamW(groups, fused=True, **kwargs)
        except Exception:
            pass
    return torch.optim.AdamW(groups, **kwargs)


@torch.no_grad()
def estimate_loss(model, train_ds, val_ds, block, batch, iters, device, autocast):
    model.eval()
    out = {}
    for name, ds, seed in (("train", train_ds, None), ("val", val_ds, 1234)):
        rng = np.random.default_rng(seed)               # fixed val batches => comparable curves
        total = 0.0
        for _ in range(iters):
            x, y = ds.sample(rng, block, batch)
            with autocast():
                _, loss = model(x.to(device), y.to(device))
            total += loss.item()
        out[name] = total / iters
    model.train()
    return out


@torch.no_grad()
def sample_text(model, sp, prompt, block, device, autocast, n_new=60, temperature=0.8, top_k=50):
    model.eval()
    idx = torch.tensor(sp.encode(prompt), dtype=torch.long, device=device)
    for _ in range(n_new):
        with autocast():
            logits, _ = model(idx[-block:].unsqueeze(0))
        logits = logits[0, -1].float() / max(temperature, 1e-6)
        kth = torch.topk(logits, min(top_k, logits.size(-1)))[0][-1]
        logits = torch.where(logits < kth, torch.full_like(logits, float("-inf")), logits)
        nxt = torch.multinomial(torch.softmax(logits, dim=-1), 1)
        idx = torch.cat([idx, nxt])
    model.train()
    return sp.decode(idx.tolist())


def probe_batch_size(model, cfg, device, autocast, max_batch):
    """Largest micro-batch (from a fixed ladder) whose fwd+bwd fits in memory; keeps one rung of headroom."""
    ladder = [b for b in (64, 48, 32, 24, 16, 8, 4) if b <= max_batch] or [4]
    T, V = cfg["block_size"], cfg["vocab_size"]
    for i, b in enumerate(ladder):
        try:
            x = torch.randint(0, V, (b, T), device=device)
            with autocast():
                _, loss = model(x, x)
            loss.backward()
            model.zero_grad(set_to_none=True)
            del x, loss
            return ladder[i + 1] if i + 1 < len(ladder) else b
        except RuntimeError as exc:
            if "out of memory" not in str(exc).lower():
                raise
            model.zero_grad(set_to_none=True)
            if device.startswith("cuda"):
                torch.cuda.empty_cache()
    raise RuntimeError("Even micro-batch 4 does not fit in GPU memory.")


def atomic_save(obj, path):
    tmp = path + ".tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)


# --------------------------------------------------------------------------- main
def parse_args():
    p = argparse.ArgumentParser(description="Train Saudade v4 (fast)")
    p.add_argument("--train-bin", default=TRAIN_CONFIG["train_bin"])
    p.add_argument("--val-bin", default=TRAIN_CONFIG["val_bin"])
    p.add_argument("--tokenizer", default="tokenizer.model")
    p.add_argument("--checkpoint-dir", default="checkpoints")
    p.add_argument("--experiment-name", default=TRAIN_CONFIG["experiment_name"])
    p.add_argument("--resume", default=None)
    p.add_argument("--no-auto-resume", action="store_true")

    p.add_argument("--time-budget-min", type=float, default=None,
                   help="wall-clock training budget; LR schedule follows it")
    p.add_argument("--steps", type=int, default=TRAIN_CONFIG["steps"], help="hard cap on steps")
    p.add_argument("--batch-size", default="32", help="per-GPU micro-batch, or 'auto'")
    p.add_argument("--max-auto-batch", type=int, default=48)
    p.add_argument("--grad-accum-steps", type=int, default=1)
    p.add_argument("--max-lr", type=float, default=6e-4)
    p.add_argument("--min-lr", type=float, default=6e-5)
    p.add_argument("--warmup-steps", type=int, default=300)
    p.add_argument("--weight-decay", type=float, default=0.1)
    p.add_argument("--beta2", type=float, default=0.95)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--dropout", type=float, default=0.0,
                   help="0.0 is right when you see < ~2 passes over the data")

    p.add_argument("--eval-interval", type=int, default=500)
    p.add_argument("--eval-iters", type=int, default=20)
    p.add_argument("--log-interval", type=int, default=100)
    p.add_argument("--sample-interval", type=int, default=2000)
    p.add_argument("--ckpt-minutes", type=float, default=10.0)

    p.add_argument("--precision", default="auto", choices=["auto", "bf16", "fp16", "fp32"])
    p.add_argument("--compile", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--compile-mode", default="default")
    p.add_argument("--benchmark", action="store_true", help="60 steps, report tokens/s, write nothing")
    p.add_argument("--model-override", default=None, help="JSON merged into CONFIG (smoke tests)")
    p.add_argument("--seed", type=int, default=TRAIN_CONFIG["seed"])
    return p.parse_args()


def main():
    args = parse_args()
    is_dist, rank, world, local_rank, device = setup_dist()
    master = rank == 0
    on_cuda = device.startswith("cuda")

    torch.manual_seed(args.seed)
    if on_cuda:
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")

    os.makedirs(args.checkpoint_dir, exist_ok=True)
    logger = Logger(TRAIN_CONFIG["log_file"], master and not args.benchmark)
    log = logger.log

    cfg = dict(CONFIG)
    cfg["dropout"] = args.dropout
    if args.model_override:
        cfg.update(json.loads(args.model_override))

    sp = spm.SentencePieceProcessor()
    sp.load(args.tokenizer)
    vocab_size = sp.get_piece_size()
    assert vocab_size == cfg["vocab_size"], f"tokenizer vocab {vocab_size} != config {cfg['vocab_size']}"
    dtype = np.uint16 if vocab_size <= 65536 else np.uint32
    train_ds, val_ds = TokenData(args.train_bin, dtype), TokenData(args.val_bin, dtype)
    meta = {"train_tokens": len(train_ds), "val_tokens": len(val_ds),
            "train_fingerprint": dataset_fingerprint(args.train_bin),
            "val_fingerprint": dataset_fingerprint(args.val_bin)}
    git_commit = get_git_commit()

    amp_dtype, use_scaler = resolve_precision(args.precision, device)

    def autocast():
        if amp_dtype is None:
            return contextlib.nullcontext()
        return torch.autocast(device_type="cuda", dtype=amp_dtype)

    raw_model = SaudadeV4(cfg).to(device)
    block = cfg["block_size"]
    n_params = raw_model.num_params()

    # ---- micro-batch size
    if str(args.batch_size).lower() == "auto":
        batch = probe_batch_size(raw_model, cfg, device, autocast, args.max_auto_batch) if on_cuda else 8
        if is_dist:
            t = torch.tensor([batch], device=device)
            dist.all_reduce(t, op=dist.ReduceOp.MIN)
            batch = int(t.item())
    else:
        batch = int(args.batch_size)
    accum = max(1, args.grad_accum_steps)
    tokens_per_step = world * batch * accum * block
    total_steps = 60 if args.benchmark else args.steps
    budget_s = None if (args.time_budget_min is None or args.benchmark) else args.time_budget_min * 60

    optimizer = make_optimizer(raw_model, args.weight_decay, args.max_lr, args.beta2, on_cuda)
    scaler = make_scaler(use_scaler)

    # ---- resume
    start_step, tokens_seen, best_val, prior_seconds = 0, 0, float("inf"), 0.0
    resume_path = args.resume
    last_path = os.path.join(args.checkpoint_dir, "checkpoint_last.pt")
    if resume_path is None and not args.no_auto_resume and not args.benchmark and os.path.exists(last_path):
        resume_path = last_path
    if resume_path:
        ck = torch.load(resume_path, map_location=device)
        raw_model.load_state_dict(ck["model_state"])
        if "optimizer_state" in ck:
            optimizer.load_state_dict(ck["optimizer_state"])
        if "scaler_state" in ck:
            scaler.load_state_dict(ck["scaler_state"])
        best_val = ck.get("best_val_loss", best_val)
        tokens_seen = ck.get("tokens_seen", 0)
        prior_seconds = ck.get("train_seconds", 0.0)
        start_step = ck["step"] + 1
        log(f"Resumed from {resume_path} at step {start_step} "
            f"({tokens_seen:,} tokens, {prior_seconds / 60:.1f} min already trained)")

    # ---- torch.compile with a safety net (compile errors surface lazily, so dry-run once now)
    train_model = raw_model
    compiled = False
    if args.compile and hasattr(torch, "compile"):
        try:
            candidate = torch.compile(raw_model, mode=args.compile_mode)
            xb = torch.randint(0, vocab_size, (batch, block), device=device)
            with autocast():
                _, l = candidate(xb, xb)
            l.backward()
            optimizer.zero_grad(set_to_none=True)
            del xb, l
            train_model, compiled = candidate, True
        except Exception as exc:
            optimizer.zero_grad(set_to_none=True)
            log(f"[warn] torch.compile failed ({type(exc).__name__}: {str(exc)[:160]}) -> running eager")
    ddp_model = DDP(train_model, device_ids=[local_rank] if on_cuda else None,
                    gradient_as_bucket_view=True) if is_dist else train_model

    # ---- banner
    flops_per_token = 6 * n_params + 12 * cfg["layers"] * cfg["embed_size"] * block
    peak = peak_tflops(device)
    log("=" * 64)
    log("SAUDADE V4 — FAST TRAINER".center(64))
    log("=" * 64)
    log(f"Train / val tokens : {meta['train_tokens']:,} / {meta['val_tokens']:,}")
    log(f"Parameters         : {n_params / 1e6:.2f} M   (dropout {cfg['dropout']})")
    log(f"Device(s)          : {world} x {torch.cuda.get_device_name(device) if on_cuda else 'CPU'}")
    log(f"Precision          : {str(amp_dtype).replace('torch.', '') if amp_dtype else 'fp32'}"
        f"{' + GradScaler' if use_scaler else ''}   compile: {compiled}")
    log(f"Micro-batch / GPU  : {batch}   accum: {accum}   tokens/step: {tokens_per_step:,}")
    log(f"Max steps          : {total_steps:,}   time budget: "
        f"{f'{budget_s / 60:.0f} min' if budget_s else 'none'}")
    log(f"LR                 : {args.max_lr} -> {args.min_lr}  (warmup {args.warmup_steps}, beta2 {args.beta2})")
    log(f"Git / fingerprint  : {git_commit or 'n/a'} / {meta['train_fingerprint']}")
    log("=" * 64)

    loader = Prefetcher(train_ds, block, batch, device, seed=args.seed + 1000 * rank)

    def build_ckpt(step, loss, full):
        ck = {"model_state": raw_model.state_dict(), "config": cfg, "tokenizer": args.tokenizer,
              "step": step, "tokens_seen": tokens_seen, "loss": loss, "best_val_loss": best_val,
              "dataset_manifest": meta, "git_commit": git_commit,
              "train_seconds": prior_seconds + (time.time() - t_loop0)}
        if full:
            ck["optimizer_state"] = optimizer.state_dict()
            ck["scaler_state"] = scaler.state_dict()
            ck["train_config"] = vars(args)
        return ck

    # ---- training loop
    raw_model.train()
    K = 20                                                    # rank-sync / timing window
    sync = {"elapsed": prior_seconds, "step": start_step, "sps": 0.0}
    t_loop0 = time.time()
    win_t0, win_over, win_start = time.time(), 0.0, start_step
    last_ckpt_t = time.time()
    last_loss = torch.zeros((), device=device)
    bench_sps = []
    step = start_step
    stop = False

    while step < total_steps and not stop:
        elapsed_est = sync["elapsed"] + (step - sync["step"]) * sync["sps"]
        progress = max(step / total_steps, (elapsed_est / budget_s) if budget_s else 0.0)
        lr = lr_at(step, progress, args.warmup_steps, total_steps, args.max_lr, args.min_lr)
        for g in optimizer.param_groups:
            g["lr"] = lr

        optimizer.zero_grad(set_to_none=True)
        loss_acc = torch.zeros((), device=device)
        for micro in range(accum):
            x, y = loader.next()
            ctx = ddp_model.no_sync() if (is_dist and micro < accum - 1) else contextlib.nullcontext()
            with ctx:
                with autocast():
                    _, loss = ddp_model(x, y)
                    loss = loss / accum
                scaler.scale(loss).backward()
            loss_acc += loss.detach()                       # stays on GPU: no sync
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(raw_model.parameters(), args.grad_clip)
        scaler.step(optimizer)
        scaler.update()
        tokens_seen += tokens_per_step
        last_loss = loss_acc
        step += 1                                           # `step` now == completed steps

        # ---- window sync: one tiny broadcast so every rank uses the SAME lr / stop decision
        if step % K == 0 or step == total_steps:
            if on_cuda:
                torch.cuda.synchronize()
            now = time.time()
            sps = max(now - win_t0 - win_over, 1e-9) / max(step - win_start, 1)
            elapsed_now = prior_seconds + (now - t_loop0)
            flag = 1.0 if (budget_s and elapsed_now >= budget_s) else 0.0
            t = torch.tensor([elapsed_now, sps, flag], dtype=torch.float64, device=device)
            if is_dist:
                dist.broadcast(t, src=0)
            sync.update(elapsed=float(t[0]), step=step, sps=float(t[1]))
            stop = bool(t[2] > 0.5)
            if args.benchmark:
                bench_sps.append(sync["sps"])
            win_t0, win_over, win_start = time.time(), 0.0, step

        if master and step % args.log_interval == 0 and not args.benchmark:
            tps = tokens_per_step / max(sync["sps"], 1e-9)
            mfu = f"{100 * tps / world * flops_per_token / (peak * 1e12):.1f}%" if peak else "n/a"
            eta = f"{max(budget_s - sync['elapsed'], 0) / 60:.1f} min left" if budget_s else ""
            mem = f"{torch.cuda.max_memory_allocated(device) / 1e9:.1f}GB" if on_cuda else "-"
            log(f"step {step:>6} | loss {last_loss.item():.4f} | lr {lr:.2e} | {tps:,.0f} tok/s | "
                f"MFU {mfu} | mem {mem} | {sync['elapsed'] / 60:.1f} min {eta}")

        if args.benchmark:
            continue

        # ---- rank-0-only extras; their time is excluded from the throughput window
        if master:
            t_x = time.time()
            if step % args.eval_interval == 0:
                losses = estimate_loss(raw_model, train_ds, val_ds, block, min(batch, 16),
                                       args.eval_iters, device, autocast)
                log(f"  eval @ {step}: train {losses['train']:.4f} | val {losses['val']:.4f} | "
                    f"tokens {tokens_seen:,}")
                if losses["val"] < best_val:
                    best_val = losses["val"]
                    atomic_save(build_ckpt(step - 1, last_loss.item(), False),
                                os.path.join(args.checkpoint_dir, "checkpoint_best.pt"))
            if args.sample_interval and step % args.sample_interval == 0:
                log("--- sample ---")
                log(sample_text(raw_model, sp, TRAIN_CONFIG["sample_prompt"], block, device, autocast))
                log("--------------")
            if time.time() - last_ckpt_t > args.ckpt_minutes * 60:
                atomic_save(build_ckpt(step - 1, last_loss.item(), True), last_path)
                last_ckpt_t = time.time()
                log(f"  saved {last_path}")
            win_over += time.time() - t_x

    # ---- finish
    if args.benchmark:
        if master:
            good = bench_sps[1:] or bench_sps               # drop the warm-up window
            sps = sum(good) / len(good)
            tps = tokens_per_step / sps
            print("\n" + "=" * 56)
            print(f"BENCHMARK  {world} x {torch.cuda.get_device_name(device) if on_cuda else 'CPU'}"
                  f"  | micro-batch {batch} | compile {compiled}")
            print(f"  {tps:,.0f} tokens/s   ({sps * 1000:.0f} ms/step, {tokens_per_step:,} tok/step)")
            if peak:
                print(f"  MFU ~ {100 * tps / world * flops_per_token / (peak * 1e12):.1f}% of {peak} TFLOPs peak")
            for m in (30, 45, 50, 60):
                print(f"  in {m} min -> ~{tps * m * 60 / 1e6:,.0f}M tokens "
                      f"({tps * m * 60 / max(meta['train_tokens'], 1):.1f} passes of your train.bin)")
            print("=" * 56)
    else:
        if master:
            losses = estimate_loss(raw_model, train_ds, val_ds, block, min(batch, 16),
                                   args.eval_iters * 2, device, autocast)
            log(f"FINAL eval: train {losses['train']:.4f} | val {losses['val']:.4f}")
            best_val = min(best_val, losses["val"])
            final = {"model_state": raw_model.state_dict(), "config": cfg, "tokenizer": args.tokenizer,
                     "step": step - 1, "tokens_seen": tokens_seen, "best_val_loss": best_val,
                     "dataset_manifest": meta, "git_commit": git_commit}
            atomic_save(final, "saudade_v4.pt")
            if os.path.exists(last_path):
                os.remove(last_path)                        # finished: don't auto-resume next time
            total_min = (prior_seconds + time.time() - t_loop0) / 60
            log(f"Training complete in {total_min:.1f} min -> saudade_v4.pt  "
                f"(best val {best_val:.4f}, {tokens_seen:,} tokens, {step:,} steps)")
            if args.experiment_name:
                exp = save_experiment_snapshot(
                    args.experiment_name, base_dir=".",
                    files_to_copy=["config.py", TRAIN_CONFIG["log_file"], "data_manifest.json"],
                    metrics={"best_val_loss": best_val, "final_step": step - 1, "tokens_seen": tokens_seen,
                             "params": n_params, "git_commit": git_commit, "minutes": total_min})
                log(f"Experiment snapshot: {exp}")

    if is_dist:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
