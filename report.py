"""Render one verified run into markdown, and (production only) publish it to results/ and README.md.

    python report.py                     # current production run
    python report.py --run-id <id>
    python report.py --allow-incomplete  # render incomplete stages with a banner; never touches README
    CB_SMOKE=1 python report.py          # smoke run -> runs/smoke/<id>/REPORT.md only

Transactional rules:
  * Every stage result is loaded through Run.load_stage_result, which checks its
    sha256 against the run manifest and its identity hash against the run. A result
    from another run, another model, another dataset or a smoke run is rejected.
  * The README and results/v3/ are updated only if every required stage is
    `complete`, the run is a production run, and all files are written atomically.
    A failed or partial run never overwrites the last published report.
  * Numbers quoted as speedups are labelled with their promotion status
    (validated / failed_validation); a failed contract is shown, not hidden.
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import sys

import common
from orchestration import runs as rr
from orchestration.atomic import atomic_write_json, atomic_write_text

START, END = "<!-- RESULTS:START -->", "<!-- RESULTS:END -->"
REQUIRED = ("stage2a_onnx", "stage3_quantize", "stage4a_executorch")
OPTIONAL = ("stage5_aihub", "stage6_apple")


def f(v, fmt="{:.2f}", none="–"):
    return none if v is None else fmt.format(v)


def ci(c, fmt="{:.1f}"):
    return "–" if not c else f"[{fmt.format(c[0])}, {fmt.format(c[1])}]"


def lat_cell(l):
    if not l:
        return "–"
    s = l.get("summary", {})
    p99 = s.get("p99_ms")
    return (f"{l['p50_ms']:.3f} ms {ci(s.get('p50_ci95_ms'), '{:.3f}')}"
            + (f", p99 {p99:.3f}" if p99 is not None else ""))


def kernels(ops):
    keep = ["QLinearConv", "ConvInteger", "DynamicQuantizeLinear", "FusedConv", "Conv", "QLinearAdd", "QGemm",
            "DynamicQuantizeMatMul", "QuantizeLinear", "DequantizeLinear", "ReorderInput", "ReorderOutput"]
    return ", ".join(f"{ops[k]} {k}" for k in keep if ops.get(k)) or "–"


def env_line(doc):
    h, v = doc.get("hardware", {}), doc.get("runtime_versions", {})
    return (f"_{h.get('chip') or h.get('processor')}, {h.get('cpu_count')} cores, {h.get('system')}; "
            f"torch {v.get('torch')}, onnxruntime {v.get('onnxruntime')}, executorch {v.get('executorch')}_")


def render(run: rr.Run, docs: dict, statuses: dict) -> str:
    m = run.manifest
    out = [f"_Run `{run.run_id}` ({run.mode}), git `{(m.get('git_commit') or 'unknown')[:10]}`"
           f"{' (dirty tree)' if m.get('git_dirty') else ''}, model sha `{m['model_sha256'][:12]}`, "
           f"dataset sha `{m['dataset_sha256'][:12]}`. Test-split note: {m.get('test_independence')}._", ""]
    if run.mode != "production":
        out.insert(0, "> **SMOKE RUN: random weights, random images. These numbers are not results.**\n")
    bad = {k: v for k, v in statuses.items() if v not in ("complete", "not_run")}
    if bad:
        out.insert(0, f"> **Incomplete run:** {bad}. Numbers below are partial.\n")

    s2 = docs.get("stage2a_onnx")
    if s2:
        t = s2["torch_fp32"]["dev"]
        o = s2["onnx_fp32"]
        out += ["### fp32 reference (MobileNetV2, Imagenette dev split, 1000-way head)", "", env_line(s2), "",
                "| Path | Top-1 [95% CI] | Top-5 | Images | Max \\|Δlogit\\| vs PyTorch | Contract |", "|---|---|---|---|---|---|",
                f"| PyTorch eager | {t['top1']:.2f}% {ci(t['top1_ci95'])} | {t['top5']:.2f}% | {t['n']} | – | – |",
                f"| ONNX Runtime | {o['top1']:.2f}% {ci(o['top1_ci95'])} | {o['top5']:.2f}% | {o['n']} | "
                f"{o['logit_max_abs_diff']:.1e} | {s2['contracts'][0]['status']} |", ""]

    s3 = docs.get("stage3_quantize")
    if s3:
        v = s3["variants"]
        tags = list(s3["thread_configs"])
        out += ["### Stage 3: int8 PTQ with ONNX Runtime (CPU)", "", env_line(s3), "",
                f"Calibration: {s3['n_calib_requested']} requested / {s3['n_calib_available']} cached train images. "
                f"Eval split: `{s3['split']}`. Latency: {s3['latency_method']}; p50 with 95% block-bootstrap CI.", "",
                "| Variant | Top-1 | Δ vs fp32 [95% CI] | Agrees w/ fp32 | Status | "
                + " | ".join(f"p50 {t}" for t in tags) + " | Size | Kernels ORT runs (" + tags[0] + ") |",
                "|---|---|---|---|---|" + "---|" * len(tags) + "---|---|"]
        for name, r in v.items():
            vs = r.get("vs_fp32", {})
            out.append(f"| `{name}` | {r['top1']:.2f}% | {vs.get('delta_pp', 0):+.2f} pp {ci(vs.get('delta_ci95_pp'))} | "
                       f"{f(r.get('top1_agreement_vs_fp32'), '{:.2f}%')} | {r['promotion']} | "
                       + " | ".join(f"{lat_cell(r.get(f'latency_{t}'))} ({r.get(f'speedup_{t}', 0):.2f}x)" for t in tags)
                       + f" | {r['size_bytes'] / 1e6:.1f} MB | {kernels(r['graphs'][tags[0]]['runtime_ops'])} |")
        wr = s3["weight_ranges"]
        if wr.get("worst_layers"):
            w = wr["worst_layers"][0]
            out += ["", f"Per-channel weight range spread (BN-folded): median {f(wr['median_range_ratio_depthwise'], '{:.1f}')}x "
                    f"depthwise vs {f(wr['median_range_ratio_pointwise'], '{:.1f}')}x pointwise; worst `{w['node']}` "
                    f"{w['range_ratio']:.0f}x ({w['min_channel_int8_levels']:.2f} of 127 levels for its smallest channel "
                    "under one per-tensor scale).", ""]

    s4 = docs.get("stage4a_executorch")
    if s4:
        v = s4["variants"]
        out += ["### Stage 4a: ExecuTorch, portable vs XNNPACK (CPU)", "", env_line(s4), "",
                f"Threadpool: {s4.get('threadpool_threads')} threads.", "",
                "| Program | Delegated / fallback ops | Top-1 (n) | vs own ref: agree, disagreements beyond rounding noise | Lowering status | p50 | .pte |",
                "|---|---|---|---|---|---|---|"]
        for name, r in v.items():
            d, low = r["delegation"], r["lowering_vs_own_ref"]
            mg = low["margin"]
            expl = low.get("explanation", {}).get("status", "–")
            out.append(f"| `{name}` | {d['delegated_ops']} / {d['non_delegated_ops']} | {r['top1']:.2f}% ({r['n']}) | "
                       f"{low['top1_agreement_pct']:.2f}%, {len(mg['disagreements_beyond_noise'])}/{mg['n_disagree']}"
                       f" ({expl}) | {r['promotion']} | {lat_cell(r.get('latency'))} | {r['size_bytes'] / 1e6:.1f} MB |")
        sp = s4["speedups"]
        out += ["", "Speedups by mechanism (p50 ratios): "
                f"delegation (portable → XNNPACK fp32) {f(sp['delegation_portable_fp32_to_xnnpack_fp32'], '{:.1f}x')}; "
                f"precision (XNNPACK fp32 → int8, same backend) {f(sp['precision_xnnpack_fp32_to_xnnpack_int8'], '{:.2f}x')}"
                f"{'' if sp.get('int8_ratio_is_validated') else ' **(int8 lowering not validated)**'}; "
                f"combined {f(sp['combined_portable_fp32_to_xnnpack_int8'], '{:.0f}x')} (mixes both, not a headline).", ""]
        cs = s4.get("common_subset")
        if cs:
            out += [f"Common-subset accuracy (same {cs['n']} images for every program): "
                    + ", ".join(f"`{n}` {p['cand_top1']:.1f}%" for n, p in cs["programs"].items()), ""]

    s5 = docs.get("stage5_aihub")
    if s5:
        out += [f"### Stage 5: on-device, Qualcomm AI Hub ({s5['device_requested']}), {s5['n_eval']} `{s5['split']}` images", "",
                "| Variant | Status | On-device p50 | Units (layers) | Top-1 vs local fp32 (same images) | Δ [95% CI] | Agree | Non-inferior | Jobs |",
                "|---|---|---|---|---|---|---|---|---|"]
        for name, r in s5["variants"].items():
            jobs = " ".join(f"[{k}]({u})" for k, u in s5["jobs"].get(name, {}).items() if u)
            if r.get("status") != "complete":
                out.append(f"| `{name}` | {r.get('status')}: {r.get('failure', {}).get('kind', '')} | | | | | | | {jobs} |")
                continue
            a = r["accuracy"]
            units = ", ".join(f"{k} {c}" for k, c in r["compute_unit_layers"].items())
            out.append(f"| `{name}` | complete | {f(r.get('inference_ms_p50_all') or r.get('inference_ms'), '{:.3f} ms')} | "
                       f"{units} | {a['cand_top1']:.2f}% vs {a['base_top1']:.2f}% | {a['delta_pp']:+.2f} {ci(a['delta_ci95_pp'])} | "
                       f"{a['prediction_agreement_pct']:.1f}% | {a.get('non_inferior')} | {jobs} |")
        if s5.get("qio_vs_float_io"):
            q = s5["qio_vs_float_io"]
            out += ["", f"Quantized I/O vs float I/O (same weights): argmax agreement {q['top1_agreement_pct']:.2f}%, "
                    f"max difference {q['max_diff_in_output_steps']:.2f} output steps.", ""]
        out.append("")

    s6 = docs.get("stage6_apple")
    if s6:
        out += ["### Stage 6: Apple Silicon (Core ML)", "", env_line(s6), "",
                "| Variant | Requested units | Status | Top-1 | Agree w/ fp32 | p50 | Placement evidence |", "|---|---|---|---|---|---|---|"]
        for name, r in s6["variants"].items():
            if r.get("status") != "complete":
                out.append(f"| `{name}` | {r.get('compute_units')} | {r.get('status')}: {r.get('error', '')[:60]} | | | | |")
                continue
            pl = r.get("placement", {})
            out.append(f"| `{name}` | {r['compute_units']} | {r['promotion']} | {r['top1']:.2f}% | "
                       f"{r['top1_agreement_vs_fp32']:.2f}% | {lat_cell(r.get('latency'))} | "
                       f"{pl.get('summary', pl.get('status', '–'))} |")
        out.append("")
    finals = {k: v for k, v in docs.items() if "@" in k}
    if finals:
        out += ["### Final evaluation on locked splits", "",
                "Run once, after every configuration choice was made on the dev split. `holdout` is ImageNetV2 "
                "(independent of the pretrained weights and of every decision here); `test` is the other half of "
                "Imagenette val, which V2 had already looked at.", "",
                "| Stage | Split | Variant | n | Top-1 | Δ vs fp32 [95% CI] | Agrees w/ fp32 | Non-inferior |",
                "|---|---|---|---|---|---|---|---|"]
        for k, d in sorted(finals.items()):
            stage, split = k.split("@")
            for name, r in d.get("variants", {}).items():
                a = r.get("vs_fp32") or r.get("accuracy")
                if not a:
                    continue
                out.append(f"| {stage} | {split} | `{name}` | {a['n']} | {a['cand_top1']:.2f}% | "
                           f"{a['delta_pp']:+.2f} {ci(a['delta_ci95_pp'])} | {a['prediction_agreement_pct']:.1f}% | "
                           f"{a.get('non_inferior', '–')} |")
        out.append("")
    return "\n".join(out)


def publish(run: rr.Run, docs: dict, md: str):
    """Atomic publication: results/v3/<files> via a temp dir swap, then README."""
    dest = common.ROOT / "results" / "v3"
    tmp = common.ROOT / "results" / f".v3-{run.run_id}.tmp"
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    for k, d in docs.items():
        atomic_write_json(tmp / f"{k}.json", d)
    atomic_write_json(tmp / "manifest.json", run.manifest)
    atomic_write_text(tmp / "RESULTS.md", md + "\n")
    old = common.ROOT / "results" / ".v3-old"
    shutil.rmtree(old, ignore_errors=True)
    if dest.exists():
        dest.replace(old)
    tmp.replace(dest)
    shutil.rmtree(old, ignore_errors=True)
    readme = common.ROOT / "README.md"
    text = readme.read_text()
    if START in text and END in text:
        text = re.sub(re.escape(START) + ".*?" + re.escape(END), lambda _: f"{START}\n{md}\n{END}", text, flags=re.S)
        atomic_write_text(readme, text)
        print("[report] README.md results section updated")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", default=None)
    ap.add_argument("--no-readme", action="store_true")
    ap.add_argument("--allow-incomplete", action="store_true")
    args = ap.parse_args(argv)

    run = rr.open_run(common.ROOT, common.MODE, args.run_id)
    docs, statuses, errors = {}, {}, []
    finals = [k for k in run.manifest.get("stages", {}) if "@" in k]
    for stage in REQUIRED + OPTIONAL + tuple(finals):
        if stage not in run.manifest.get("stages", {}):
            statuses[stage] = "not_run"
            if stage in REQUIRED:
                errors.append(f"{stage}: not run")
            continue
        try:
            docs[stage] = run.load_stage_result(stage, require_complete=not args.allow_incomplete)
            statuses[stage] = docs[stage]["status"]
        except rr.ArtifactMismatchError as e:
            statuses[stage] = "rejected"
            errors.append(str(e))
    md = render(run, docs, statuses)
    atomic_write_text(run.dir / "REPORT.md", md + "\n")
    print(f"[report] wrote {run.dir / 'REPORT.md'}")
    if errors:
        print("[report] not publishing:\n  " + "\n  ".join(errors), file=sys.stderr)
        return 2 if not args.allow_incomplete else 0
    if run.mode != "production" or args.no_readme or args.allow_incomplete:
        return 0
    publish(run, docs, md)
    return 0


if __name__ == "__main__":
    sys.exit(main())
