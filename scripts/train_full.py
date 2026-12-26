"""EXP-003. Start with srun (two or four tasks on one node)."""
import os
import sys
import time
import json
import hashlib
import statistics
import subprocess
from pathlib import Path

START = time.time()
ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
GPU = sys.argv[1]
if GPU not in ("v100", "a100"):
    raise ValueError(GPU)
JOB = os.environ["SLURM_JOB_ID"]
RESTART = int(os.getenv("SLURM_RESTART_COUNT", "0"))
RETRY = int(os.getenv("NUMERICAL_RETRY", "0"))
RUN = f"{JOB}_r{RESTART}" + (f"_n{RETRY}" if RETRY else "")
WS = Path(os.environ["CODEC_WORKSPACE"])
BASE = ROOT / "experiments/EXP-003_training_ls/full" / GPU
CFG = BASE / "configs/training.yaml"
OUT = BASE / "results" / RUN
STORE = WS / "checkpoints/EXP-003/full" / GPU
RES = STORE / "resume"
AVG = STORE / "averaging"
DONE = STORE / "final/COMPLETED.json"
STOP = BASE / "STOP"
SCRIPT = ROOT / f"slurm/full_{GPU}.sbatch"
RANK = int(os.environ["SLURM_PROCID"])
if not WS.is_dir() or not CFG.is_file():
    raise RuntimeError("Missing workspace or configuration")
for d in (RES, AVG, DONE.parent, OUT):
    d.mkdir(exist_ok=True, parents=True)
if DONE.exists() or STOP.exists():
    print("Completed or stopped by user", flush=True)
    sys.exit(0)
WORLD_SIZE = int(os.environ["SLURM_NTASKS"])
if WORLD_SIZE not in (2, 4):
    raise RuntimeError("Expected 2 or 4 Slurm tasks")
print("FULL TRAINING", GPU, RUN, "rank", RANK, flush=True)

import torch
import torch.distributed as dist
import lightning.pytorch as pl
from lightning.pytorch.loggers import TensorBoardLogger
from omegaconf import OmegaConf
from nemo.collections.asr.models import EncDecRNNTBPEModel
from nemo.utils.trainer_utils import resolve_trainer_cfg

cfg = OmegaConf.load(CFG)
c = cfg.training_control
target = int(c.target_steps)
if not (cfg.trainer.max_steps == target == 80000 and
        cfg.trainer.devices == 2 and c.gpu == GPU and
        cfg.model.train_ds.batch_size * 2 * cfg.trainer.accumulate_grad_batches == 2048):
    raise ValueError("Unexpected training configuration")
digest = hashlib.sha256(CFG.read_bytes()).hexdigest()


def write(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, default=str) + "\n")
    tmp.replace(path)


def event(kind, **fields):
    if RANK == 0:
        msg = dict(event=kind, run=RUN, time=time.time(), **fields)
        line = json.dumps(msg, default=str)
        print(line, flush=True)
        with (OUT / "events.jsonl").open("a") as f:
            f.write(line + "\n")


def latest():
    files = sorted(RES.glob("step_*.ckpt"))
    return files[-1] if files else None


def step_of(path):
    return int(path.stem.split("_")[1]) if path else 0


def save(t, folder, count, weights=False):
    path = folder / f"step_{t.global_step:08d}.ckpt"
    tmp = path.with_suffix(".partial")
    begin = time.monotonic()
    t.save_checkpoint(str(tmp), weights_only=weights)
    t.strategy.barrier()
    if t.is_global_zero:
        if tmp.stat().st_size == 0:
            raise RuntimeError("Empty checkpoint")
        tmp.replace(path)
        for old in sorted(folder.glob("step_*.ckpt"))[:-int(count)]:
            old.unlink()
        event("saved", step=t.global_step, path=path, seconds=time.monotonic()-begin)
    t.strategy.barrier()


class Control(pl.Callback):
    def __init__(self, initial):
        self.initial = self.prev = initial
        self.end = int(os.environ.get("SLURM_JOB_END_TIME", "0"))
        if self.end <= 0:
            # Fallback for clusters without SLURM_JOB_END_TIME.
            self.end = START + (3 if GPU == "a100" else 480)*3600 - 120
        self.deadline = self.end - 60*int(c.shutdown_margin_minutes)
        self.reason = ""
        self.samples = 0
        self.times = []
        self.losses = []

    def on_save_checkpoint(self, trainer, pl_module, checkpoint):
        checkpoint["exp003_config_sha256"] = digest

    def on_load_checkpoint(self, trainer, pl_module, checkpoint):
        if checkpoint.get("exp003_config_sha256") != digest:
            raise RuntimeError("Config changed since last checkpoint")

    def on_train_start(self, trainer, pl_module):
        name = torch.cuda.get_device_name(pl_module.device)
        if GPU not in name.lower() or trainer.world_size != WORLD_SIZE:
            raise RuntimeError(f"Unexpected GPU or world size: {name}, {trainer.world_size}")
        if trainer.global_step != self.initial:
            raise RuntimeError(f"Expected step {self.initial}, got {trainer.global_step}")
        torch.cuda.reset_peak_memory_stats(pl_module.device)
        event("start", step=self.initial, gpu=name, deadline=self.deadline,
              precision=trainer.precision, config_sha256=digest, torch=torch.__version__)
        self.t0 = self.saved = time.monotonic()

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        t = trainer
        step = t.global_step
        self.samples += int(batch[1].numel())
        loss = outputs.get("loss") if isinstance(outputs, dict) else outputs
        if torch.is_tensor(loss):
            self.losses.append(loss.detach().float().mean())
        bad = torch.zeros((), dtype=torch.int32, device=pl_module.device)
        if torch.is_tensor(loss):
            bad = (~torch.isfinite(loss.detach()).all()).to(torch.int32)

        local_bad = bad.clone()
        dist.all_reduce(bad, op=dist.ReduceOp.MAX)

        if bad.item():
            if local_bad.item():
                print(json.dumps({
                    "event": "nonfinite_microbatch",
                    "rank": RANK,
                    "step": step,
                    "batch_idx": batch_idx,
                    "audio_lengths": batch[1].detach().cpu().tolist(),
                    "text_lengths": batch[3].detach().cpu().tolist()
                }), flush=True)

            if t.is_global_zero:
                write(OUT / "NONFINITE.json", {
                    "step": step,
                    "batch_idx": batch_idx,
                    "run": RUN
                })

            t.strategy.barrier()
            raise RuntimeError("Non-finite microbatch loss")

        if step == self.prev:
            return
        self.prev = step
        device = pl_module.device
        total = torch.tensor(self.samples, device=device, dtype=torch.long)
        dist.all_reduce(total)
        self.samples = 0
        # Lightning automatic optimization returns accumulation-normalized loss.
        loss_sum = None
        if self.losses:
            value = torch.stack(self.losses).sum()
            dist.all_reduce(value)
            loss_sum = value.item()/t.world_size
            if not torch.isfinite(value).item():
                if t.is_global_zero:
                    write(OUT / "NONFINITE.json", {
                        "step": step,
                        "run": RUN
                    })
                t.strategy.barrier()
                raise RuntimeError("Non-finite training loss")
            self.losses.clear()
        torch.cuda.synchronize(device)
        now = time.monotonic()
        dt = now-self.t0
        lr = t.optimizers[0].param_groups[0]["lr"]
        n = total.item()
        peak = torch.tensor(torch.cuda.max_memory_allocated(device), device=device)
        dist.all_reduce(peak, op=dist.ReduceOp.MAX)
        if step-self.initial > int(c.benchmark_exclude_steps) and n == 2048:
            self.times.append(dt)
        if step <= 20 or step % 5 == 0 or step == self.initial+1:
            metrics = {"step_seconds":dt, "samples_per_sec":n/dt,
                       "lr":lr, "max_allocated_gib":peak.item()/2**30}
            if loss_sum is not None:
                metrics["accumulated_loss"] = loss_sum
            event("step", step=step, samples=n, **metrics)
            if t.is_global_zero:
                t.logger.log_metrics({"perf/"+k:v for k,v in metrics.items()}, step=step)
        if self.times and (step == 20 or step % 50 == 0 or step-self.initial == 20):
            recent = self.times[-100:]
            event("estimate", step=step, measured=len(recent),
                  median_seconds=statistics.median(recent),
                  remaining_compute_hours=statistics.mean(recent)*(target-step)/3600)
        flags = None
        if t.is_global_zero:
            reason = ("done" if step >= target else "manual" if STOP.exists()
                      else "time" if time.time() >= self.deadline else "")
            periodic = now-self.saved >= 60*5
            flags = (reason, periodic)
        reason, periodic = t.strategy.broadcast(flags, src=0)
        scheduled = step % int(c.averaging_interval_steps) == 0
        if scheduled:
            save(t, AVG, c.averaging_keep_last, True)
        if periodic or scheduled or reason or step in (1, 5, 20) or step == self.initial+1:
            save(t, RES, c.resume_keep_last)
            self.saved = time.monotonic()
        if reason:
            self.reason = reason
            event("stop", reason=reason, step=step)
            t.should_stop = True
        self.t0 = time.monotonic()

    def on_validation_end(self, trainer, pl_module):
        if trainer.is_global_zero and not trainer.sanity_checking:
            metrics = {k:float(v) for k,v in trainer.callback_metrics.items()
                       if "wer" in k.lower() and torch.is_tensor(v) and v.numel()==1}
            event("validation", step=trainer.global_step, metrics=metrics)
        self.t0 = time.monotonic()


def main():
    # Keep one writer per GPU family, including manual resubmissions.
    if RANK == 0:
        import fcntl
        lock = (BASE / "writer.lock").open("a")
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    resume = latest()
    initial = step_of(resume)
    if initial >= target:
        if RANK == 0:
            write(DONE, {"step":initial, "checkpoint":str(resume)})
        return
    if RANK == 0:
        state = BASE / "results/attempt.json"
        last = json.loads(state.read_text()) if state.exists() else {}
        stalls = last.get("stalls", 0)+1 if last.get("step") == initial else 0
        if stalls >= int(c.max_consecutive_failures):
            raise RuntimeError("No progress in three attempts. Inspect logs before resuming.")
        write(state, dict(step=initial, stalls=stalls, run=RUN))
        (OUT / "training.yaml").write_bytes(CFG.read_bytes())
        (OUT / "train_full.py").write_bytes(Path(__file__).read_bytes())
    pl.seed_everything(int(c.seed), workers=True)
    controller = Control(initial)
    params = resolve_trainer_cfg(cfg.trainer)
    params["log_every_n_steps"] = 100
    params["gradient_clip_val"] = 1.0
    params["gradient_clip_algorithm"] = "norm"
    event("stability_config", gradient_clip_val=1.0, checkpoint_interval_minutes=5, retry=RETRY)
    params["devices"] = WORLD_SIZE
    params["accumulate_grad_batches"] = 2048 // (cfg.model.train_ds.batch_size * WORLD_SIZE)
    event("runtime_config", log_every_n_steps=100,
          devices=WORLD_SIZE,
          accumulate_grad_batches=params["accumulate_grad_batches"])
    params["logger"] = TensorBoardLogger(str(WS/"tensorboard/EXP-003/full"),
                                         name=GPU, version=RUN)
    trainer = pl.Trainer(**params, callbacks=[controller])
    cfg.model.joint.fused_batch_size = 8
    model = EncDecRNNTBPEModel(cfg=cfg.model, trainer=trainer)

    previous_force_fp32 = model.loss._force_float32
    model.loss._force_float32 = True

    event("rnnt_precision",
          backend=type(model.loss._loss).__name__,
          previous_force_float32=previous_force_fp32,
          force_float32=model.loss._force_float32,
          fused_batch_size=cfg.model.joint.fused_batch_size)
    event("restore", checkpoint=resume, step=initial)
    trainer.fit(model, ckpt_path=str(resume) if resume else None, weights_only=False)
    if RANK != 0:
        return
    step = trainer.global_step
    if step_of(latest()) != step:
        raise RuntimeError("No matching checkpoint at end of fit")
    if step >= target:
        write(DONE, {"step":step, "checkpoint":str(latest()), "run":RUN})
        event("completed", step=step)
    elif controller.reason == "manual" or STOP.exists():
        event("paused", step=step)
    elif controller.reason == "time" and step > initial:
        # Only the parent that completed a useful segment may enqueue its successor.
        cmd = ["sbatch", "--parsable", "--dependency=afterok:"+JOB,
               "--kill-on-invalid-dep=yes", str(SCRIPT)]
        event("request_next", command=cmd)
        result = subprocess.run(cmd, check=True, text=True, stdout=subprocess.PIPE, timeout=60)
        event("next_job", response=result.stdout.strip())
    else:
        raise RuntimeError("Unexpected stop, no successor submitted")


if __name__ == "__main__":
    main()
