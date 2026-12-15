"""Command line: python -m moe_overlap {listing,manifest,download,inspect,run} ..."""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

from . import flame, hf, manifest, models, run as run_mod, traces

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_LISTING = ROOT / "data" / "listing.json"
DEFAULT_MANIFEST = ROOT / "manifests" / "subset_v1.csv"
DEFAULT_DATA = ROOT / "data" / "traces"
DEFAULT_CACHE = ROOT / "data" / "cache"


def cmd_listing(a):
    files = hf.list_files()
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(files))
    print(f"{len(files)} files, {sum(f['size'] for f in files) / 1e9:.1f} GB -> {a.out}")


def cmd_manifest(a):
    files = json.loads(a.listing.read_text())
    rows = manifest.build(files, a.models, per_benchmark=a.per_benchmark, pilot=a.pilot, seed=a.seed)
    manifest.write(rows, a.out)
    print(manifest.summary(rows))
    print(f"-> {a.out}")


def cmd_download(a):
    rows = manifest.read(a.manifest, pilot_only=a.pilot_only, models=a.models)
    items = sorted({(r.path, r.size) for r in rows})
    print(f"{len(items)} files, {sum(s for _, s in items) / 1e9:.2f} GB -> {a.data_dir}")
    try:
        print(hf.download(items, a.data_dir, workers=a.workers))
    except PermissionError as err:
        sys.exit(f"Access denied by Hugging Face: {err}\n"
                 "Accept the dataset terms with the token's account, then retry.")


def _pct(values, q):
    s = sorted(values)
    return s[min(len(s) - 1, int(q * len(s)))]


def cmd_inspect(a):
    rows = manifest.read(a.manifest, pilot_only=a.pilot_only, models=a.models)
    by_model: dict[str, list] = {}
    for r in rows:
        by_model.setdefault(r.model, []).append(r)
    for key, mrows in by_model.items():
        spec = models.get(key)
        present = [r for r in mrows if (a.data_dir / r.path).exists()]
        if a.limit:
            present = present[:a.limit]
        if not present:
            print(f"{key}: no downloaded files")
            continue
        per_bench: dict[str, tuple[list, list]] = {}
        problems, layer_counts, max_id, dropped = {}, set(), 0, 0
        for r in present:
            t = traces.load(a.data_dir / r.path, a.cache_dir, rel=r.path)
            dropped += t.dropped_last_step
            prompt, gen = per_bench.setdefault(r.benchmark, ([], []))
            prompt.append(t.prefill.shape[1])
            gen.append(t.decode.shape[1])
            layer_counts.add(len(t.moe_layers))
            max_id = max(max_id, int(t.prefill.max(initial=0)), int(t.decode.max(initial=0)))
            for p in traces.check(t, spec.n_experts, spec.top_k, spec.n_moe_layers):
                problems[p] = problems.get(p, 0) + 1
        print(f"\n{key}: {len(present)} requests | MoE layers {sorted(layer_counts)} | top-k {spec.top_k} | "
              f"largest expert id {max_id} (spec: {spec.n_experts} experts)")
        for p, n in problems.items():
            print(f"   PROBLEM in {n} requests: {p}")
        if not problems:
            print("   consistent with model spec")
        if dropped:
            print(f"   {dropped} requests had an incomplete final decode step (dropped)")
        print(f"   {'benchmark':<18} {'requests':>8}   prompt tokens: {'min':>5} {'median':>6} {'p90':>6} {'max':>6}"
              f"   generated: {'median':>6} {'max':>4}")
        for b, (prompt, gen) in sorted(per_bench.items()):
            print(f"   {b:<18} {len(prompt):>8}   {'':>15}{min(prompt):>5} {statistics.median(prompt):>6.0f} "
                  f"{_pct(prompt, 0.9):>6} {max(prompt):>6}   {'':>11}{statistics.median(gen):>6.0f} {max(gen):>4}")


def cmd_run(a):
    cfg = run_mod.Config.load(a.config, ROOT)
    if a.models:
        cfg.models = a.models
    n = run_mod.run_inference(cfg, a.out, pilot_only=a.pilot_only, limit=a.limit)
    print(f"{n} rows -> {a.out}")


def cmd_flame_fetch(a):
    cfg = run_mod.Config.load(a.config, ROOT)
    flame.fetch(cfg.flame_models, cfg.flame_dir, cfg.flame_row_group, workers=a.workers)


def cmd_train(a):
    cfg = run_mod.Config.load(a.config, ROOT)
    if a.models:
        cfg.flame_models = a.models
    n = run_mod.run_training(cfg, a.out)
    print(f"{n} rows -> {a.out}")


def cmd_baseline(a):
    cfg = run_mod.Config.load(a.config, ROOT)
    n = run_mod.run_baseline(cfg, a.out)
    print(f"{n} rows -> {a.out}")


def cmd_multicast(a):
    import tomllib
    from . import multicast

    cfg = run_mod.Config.load(a.config, ROOT)
    with open(a.config, "rb") as f:
        mc = tomllib.load(f)["multicast"]
    args = (mc["degrees"], mc["seeds"], mc["tolerances"], ROOT / mc["topology_dir"])
    if a.models is not None:
        cfg.models = a.models
        multicast.run_inference(cfg, Path(f"{a.out_prefix}_inference"), *args, pilot_only=a.pilot_only,
                                limit=a.limit)
    if a.flame_models is not None:
        cfg.flame_models = a.flame_models
        multicast.run_training(cfg, Path(f"{a.out_prefix}_training"), *args, mc["training_tokens_per_gpu"],
                               max_tokens=a.max_tokens)


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m moe_overlap")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("listing", help="fetch the dataset file listing (public, no token needed)")
    s.add_argument("--out", type=Path, default=DEFAULT_LISTING)
    s.set_defaults(func=cmd_listing)

    s = sub.add_parser("manifest", help="build the stratified subset manifest from the listing")
    s.add_argument("--listing", type=Path, default=DEFAULT_LISTING)
    s.add_argument("--out", type=Path, default=DEFAULT_MANIFEST)
    s.add_argument("--models", nargs="+", default=list(models.MODELS))
    s.add_argument("--per-benchmark", type=int, default=200)
    s.add_argument("--pilot", type=int, default=50)
    s.add_argument("--seed", type=int, default=0)
    s.set_defaults(func=cmd_manifest)

    for name, func, hlp in [("download", cmd_download, "download manifest files (needs dataset access)"),
                            ("inspect", cmd_inspect, "check downloaded traces against the model specs")]:
        s = sub.add_parser(name, help=hlp)
        s.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
        s.add_argument("--data-dir", type=Path, default=DEFAULT_DATA)
        s.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE)
        s.add_argument("--models", nargs="+")
        s.add_argument("--pilot-only", action="store_true")
        s.add_argument("--workers", type=int, default=8)
        s.add_argument("--limit", type=int, help="inspect: at most this many requests per model")
        s.set_defaults(func=func)

    s = sub.add_parser("run", help="inference traces: per-layer overlap counts over the config grid")
    s.add_argument("--config", type=Path, default=ROOT / "configs" / "experiment.toml")
    s.add_argument("--out", type=Path, default=ROOT / "results" / "inference_counts.csv")
    s.add_argument("--models", nargs="+")
    s.add_argument("--pilot-only", action="store_true")
    s.add_argument("--limit", type=int, help="at most this many requests per model and request stream (smoke tests)")
    s.set_defaults(func=cmd_run)

    s = sub.add_parser("flame-fetch", help="download the FLAME-MoE training-trace slices named in the config")
    s.add_argument("--config", type=Path, default=ROOT / "configs" / "experiment.toml")
    s.add_argument("--workers", type=int, default=8)
    s.set_defaults(func=cmd_flame_fetch)

    s = sub.add_parser("train", help="FLAME-MoE training traces: per-layer overlap counts")
    s.add_argument("--config", type=Path, default=ROOT / "configs" / "experiment.toml")
    s.add_argument("--out", type=Path, default=ROOT / "results" / "training_counts.csv")
    s.add_argument("--models", nargs="+", help="FLAME models (default: those in the config)")
    s.set_defaults(func=cmd_train)

    s = sub.add_parser("baseline", help="random-routing reference for the config grid")
    s.add_argument("--config", type=Path, default=ROOT / "configs" / "experiment.toml")
    s.add_argument("--out", type=Path, default=ROOT / "results" / "baseline_counts.csv")
    s.set_defaults(func=cmd_baseline)

    s = sub.add_parser("multicast", help="Steiner multicast trees on expanders and per-link batching")
    s.add_argument("--config", type=Path, default=ROOT / "configs" / "experiment.toml")
    s.add_argument("--out-prefix", type=Path, default=ROOT / "results" / "multicast")
    s.add_argument("--models", nargs="*", help="inference models (omit to skip inference)")
    s.add_argument("--flame-models", nargs="*", help="FLAME models (omit to skip training)")
    s.add_argument("--pilot-only", action="store_true")
    s.add_argument("--limit", type=int, help="inference: at most this many requests per model (smoke tests)")
    s.add_argument("--max-tokens", type=int, help="training: use only the first N tokens (smoke tests)")
    s.set_defaults(func=cmd_multicast)

    a = p.parse_args(argv)
    a.func(a)


if __name__ == "__main__":
    main()
