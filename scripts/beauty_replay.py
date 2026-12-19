"""Full-catalog CPU replay of SASRec evaluation over every Beauty test user."""

from __future__ import annotations

import argparse
import contextlib
import fcntl
import hashlib
import io
import json
import math
import os
import platform
import resource
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import torch

from sidrec.data import beauty, loo
from sidrec.eval.metrics import history_exclusion, metrics_from_ranks, target_ranks
from sidrec.train import idrec
from sidrec.tuning import PUBLISHED

CONFIG = PUBLISHED["sasrec"]
CHUNK = 2048
THREADS = 6


def prepare(root: Path, tmp: Path) -> None:
    raw = root / "data/raw/beauty2014/reviews_Beauty_5.json.gz"
    if not raw.exists():
        raw.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            [
                "curl",
                "-fsSL",
                "--retry",
                "3",
                "https://snap.stanford.edu/data/amazon/productGraph/categoryFiles/" + raw.name,
                "-o",
                str(raw),
            ],
            check=True,
        )
    if (
        hashlib.sha256(raw.read_bytes()).hexdigest()
        != "e5925ec99023f1dc9c7d3dff7ef34cfeacd40d1b981b5525e1e4ba9c8abc18fe"
    ):
        raise ValueError("Beauty reviews checksum mismatch")
    seq = beauty.build_sequences(beauty.read_reviews(raw))
    seq.write_parquet(tmp / "seq.parquet")
    data = loo.load(tmp / "seq.parquet")
    if len(data.seqs) != 22363 or data.n_items != 12101 or sum(map(len, data.seqs)) != 198502:
        raise AssertionError("incomplete sequence split")
    # A single shared model after one epoch of full-softmax training. Only
    # evaluation is measured. Do not compare quality with converged models.
    with contextlib.redirect_stdout(io.StringIO()):
        model, _ = idrec.train("sasrec", CONFIG, 0, data, "cpu", max_epochs=1)
    torch.save(model.state_dict(), tmp / "state.pt")


@torch.no_grad()
def worker(tmp: Path, profile: bool) -> dict:
    if Path(target_ranks.__code__.co_filename).resolve() != Path.cwd() / "src/sidrec/eval/metrics.py":
        raise RuntimeError("wrong source import")
    data = loo.load(tmp / "seq.parquet")
    split = idrec.to_device(loo.id_model_arrays(data, "test"), "cpu")
    model = idrec.build("sasrec", CONFIG, data.n_items).eval()
    model.load_state_dict(torch.load(tmp / "state.pt", map_location="cpu", weights_only=True))
    timings = {"encode": 0.0, "logits": 0.0, "mask": 0.0, "ranks": 0.0}
    chunks = []

    def now():
        return time.perf_counter() if profile else 0

    def batch(s: int):
        b = {k: v[s : s + CHUNK] for k, v in split.items()}
        t0 = now()
        states = model.encode(b["inputs"], input_ts=b["input_ts"], query_ts=b["query_ts"], last_only=True)[
            :, -1
        ]
        t1 = now()
        scores = model.logits(states)
        t2 = now()
        exclude = history_exclusion(b["inputs"], data.n_items + 1)
        t3 = now()
        ranks = target_ranks(scores, b["target"], exclude)
        t4 = now()
        timings["encode"] += t1 - t0
        timings["logits"] += t2 - t1
        timings["mask"] += t3 - t2
        timings["ranks"] += t4 - t3
        return ranks

    batch(0)
    timings = dict.fromkeys(timings, 0.0)
    cpu = time.process_time()
    t0 = time.perf_counter()
    rows = []
    for s in range(0, len(data.seqs), CHUNK):
        t = time.perf_counter()
        rows.append(batch(s))
        chunks.append(time.perf_counter() - t)
    ranks = torch.cat(rows)
    metrics = metrics_from_ranks(ranks)
    wall_s = time.perf_counter() - t0
    cpu_s = time.process_time() - cpu
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if metrics != idrec.evaluate(model, split, data.n_items):
        raise AssertionError("instrumentation changed evaluation results")
    digest = hashlib.sha256()
    for inputs in split["inputs"].split(CHUNK):
        fast = model.encode(inputs, last_only=True)[:, -1]
        if not torch.equal(fast, model.encode(inputs)[:, -1]):
            raise AssertionError("different final states")
        digest.update(fast.contiguous().numpy().tobytes())
    return dict(
        states=digest.hexdigest(),
        wall_s=wall_s,
        cpu_s=cpu_s,
        rss_bytes=peak * (1 if sys.platform == "darwin" else 1024),
        chunks_s=chunks,
        stages_s=timings if profile else None,
        metrics=metrics,
        ranks=hashlib.sha256(ranks.numpy().tobytes()).hexdigest(),
    )


def summarize(rows):
    elapsed = [r["wall_s"] for r in rows]
    lat = sorted(t for r in rows for t in r["chunks_s"])
    return {
        "users_s": len(elapsed) * 22363 / sum(elapsed),
        "median_s": statistics.median(elapsed),
        "sd_s": statistics.stdev(elapsed) if len(elapsed) > 1 else None,
        "chunk_ms": {str(q): 1000 * lat[math.ceil(q * len(lat) / 100) - 1] for q in (50, 95, 99, 99.9)},
        "rss_bytes": statistics.median(r["rss_bytes"] for r in rows),
        "cpu_s": statistics.median(r["cpu_s"] for r in rows),
    }


def replay(args):
    report = dict(
        revisions=[],
        profiles=[],
        runs=[],
        host=platform.platform(),
        python=sys.version,
        torch=torch.__version__,
        threads=THREADS,
        chunk=CHUNK,
        config=CONFIG,
    )
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.parent.mkdir(parents=True, exist_ok=True)

    @contextlib.contextmanager
    def exclusive():
        if not args.lock:
            yield
            return
        with open(args.lock, "a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            yield

    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t).resolve()
        for i, rev in enumerate(args.revisions):
            code = tmp / str(i)
            code.mkdir()
            sha = subprocess.check_output(
                ["git", "rev-parse", "--verify", rev + "^{commit}"], text=True
            ).strip()
            report["revisions"].append(sha)
            subprocess.run(
                ["tar", "-xf", "-", "-C", str(code)],
                check=True,
                input=subprocess.check_output(["git", "archive", sha, "src"]),
            )
        with exclusive():
            prepare(Path.cwd(), tmp)
        reference = None
        for pair in range(-1, args.pairs):
            with exclusive():
                order = range(len(args.revisions))
                for i in order if pair % 2 == 0 else reversed(order):
                    code = tmp / str(i)
                    cmd = [
                        sys.executable,
                        str(Path(__file__).resolve()),
                        "--worker",
                        str(tmp),
                        *(["--profile"] if pair < 0 else []),
                    ]
                    run = json.loads(
                        subprocess.check_output(
                            cmd,
                            cwd=code,
                            text=True,
                            env=os.environ | {"PYTHONPATH": str(code / "src"), "PYTHONHASHSEED": "0"},
                        )
                    )
                    reference = reference or (run["metrics"], run["ranks"], run["states"])
                    if reference != (run["metrics"], run["ranks"], run["states"]):
                        raise AssertionError("different ranking or quality")
                    report["profiles" if pair < 0 else "runs"].append(dict(pair=pair, arm=i, **run))
                    print(pair, i, run["wall_s"], run["stages_s"], flush=True)
                    args.output.write_text(json.dumps(report, indent=2) + "\n")
        if args.pairs:
            report["summary"] = [
                summarize([r for r in report["runs"] if r["arm"] == j]) for j in range(len(args.revisions))
            ]
            args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("revisions", nargs="*")
    p.add_argument("--pairs", type=int, default=6)
    p.add_argument("--output", type=Path, default=Path("data/beauty-replay.json"))
    p.add_argument("--worker", type=Path, help=argparse.SUPPRESS)
    p.add_argument("--profile", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--lock", type=Path)
    a = p.parse_args()
    torch.set_num_threads(THREADS)
    torch.set_num_interop_threads(1)
    if a.worker:
        print(json.dumps(worker(a.worker, a.profile)))
    elif len(a.revisions) in (1, 2) and a.pairs >= 0:
        replay(a)
    else:
        p.error("expected one or two git revisions")
