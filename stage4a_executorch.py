"""Stage 4a: ExecuTorch lowering of MobileNetV2, portable ops vs the XNNPACK delegate.

  portable_fp32  to_edge().to_executorch()                     (V1's path: reference kernels, no SIMD tuning)
  xnnpack_fp32   to_edge_transform_and_lower(XnnpackPartitioner)
  xnnpack_int8   PT2E static quantization (XNNPACKQuantizer, per-channel symmetric int8 weights,
                 int8 activations, same calibration images as stage 3), lowered to XNNPACK

V3 changes:
  * Accuracy comparisons that involve portable_fp32 use a common subset (the first
    --portable-eval-limit dev samples) for *every* program, so 75% on 100 images is
    never compared with 79% on 3,925.
  * Speedups are reported per mechanism: delegation (portable fp32 -> XNNPACK fp32),
    precision (XNNPACK fp32 -> XNNPACK int8, same backend) and combined (portable fp32 ->
    XNNPACK int8, labelled as such). The combined number is not the headline.
  * Lowering correctness: each program vs its own PyTorch reference on the same
    sample IDs, plus a margin analysis that tests whether disagreements are near-
    ties within measured rounding noise, plus the operator-level XNNPACK probes. The
    int8_backend_lowering contract only passes if disagreements are explained.
"""
import argparse
import json
import os

import numpy as np

import common
from benchmarks.harness import BenchConfig, interleaved
from orchestration.atomic import atomic_save_npy, atomic_write_json
from orchestration.dataset import validate_count
from validation import error_localization as el
from validation.accuracy_stats import paired_compare
from validation.contracts import evaluate_contract, promotion_status


def delegation_summary(edge_manager):
    from executorch.devtools.backend_debug import get_delegation_info
    info = get_delegation_info(edge_manager.exported_program().graph_module)
    df = info.get_operator_delegation_dataframe()
    df = df[df.op_type != "Total"]
    fallback = {r.op_type: int(r.occurrences_in_non_delegated_graphs) for r in df.itertuples()
                if r.occurrences_in_non_delegated_graphs and r.op_type != "getitem"}
    return {"num_delegated_subgraphs": int(info.num_delegated_subgraphs), "delegated_ops": int(info.num_delegated_nodes),
            "non_delegated_ops": int(info.num_non_delegated_nodes), "fallback_op_types": fallback,
            "note": "op counts, not time share; a single fallback op can dominate latency"}


def build(name, model, x, n_calib):
    import torch
    from executorch.backends.xnnpack.partition.xnnpack_partitioner import XnnpackPartitioner
    from executorch.backends.xnnpack.quantizer.xnnpack_quantizer import (XNNPACKQuantizer,
                                                                         get_symmetric_quantization_config)
    from executorch.exir import to_edge, to_edge_transform_and_lower
    from torchao.quantization.pt2e.quantize_pt2e import convert_pt2e, prepare_pt2e

    ep = torch.export.export(model, (x,))
    ref_module, calib_seen = model, None
    if name == "portable_fp32":
        edge = to_edge(ep)
    elif name == "xnnpack_fp32":
        edge = to_edge_transform_and_lower(ep, partitioner=[XnnpackPartitioner()])
    elif name == "xnnpack_int8":
        q = XNNPACKQuantizer().set_global(get_symmetric_quantization_config(is_per_channel=True))
        m = prepare_pt2e(ep.module(), q)
        calib_seen = 0
        with torch.no_grad():
            for xb, _ in common.iter_batches("calib", 1, n_calib):
                m(torch.from_numpy(xb))
                calib_seen += 1
        if calib_seen != n_calib:
            raise RuntimeError(f"calibrated on {calib_seen}, requested {n_calib}")
        m = convert_pt2e(m)
        ref_module = m
        edge = to_edge_transform_and_lower(torch.export.export(m, (x,)), partitioner=[XnnpackPartitioner()])
    else:
        raise ValueError(name)
    deleg = delegation_summary(edge)
    prog = edge.to_executorch()
    path = common.art(f"mobilenet_v2_{name}.pte")
    from orchestration.atomic import atomic_write_bytes
    atomic_write_bytes(path, bytes(prog.buffer))
    return path, bytes(prog.buffer), deleg, ref_module, calib_seen


def main(argv=None):
    import torch
    from executorch.extension.pybindings import portable_lib as et_rt

    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", nargs="*", default=["portable_fp32", "xnnpack_fp32", "xnnpack_int8"])
    ap.add_argument("--n-calib", type=int, default=common.N_CALIB_DEFAULT)
    ap.add_argument("--split", default="dev", choices=["dev", "test", "eval", "holdout"])
    ap.add_argument("--eval-limit", type=int, default=None)
    ap.add_argument("--portable-eval-limit", type=int, default=100)
    ap.add_argument("--iters", type=int, default=200)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--lowering-check-n", type=int, default=None, help="default: the whole split")
    ap.add_argument("--probe", default=None, help="xnnpack_probe JSON; default: run the probe now")
    args = ap.parse_args(argv)
    for k in ("n_calib", "portable_eval_limit", "iters", "rounds"):
        validate_count(k, getattr(args, k), allow_none=False)
    validate_count("eval_limit", args.eval_limit)
    validate_count("lowering_check_n", args.lowering_check_n)

    run = common.run()
    run.load_stage_result("stage2a_onnx")
    common.load_split("calib", args.n_calib)
    model = common.get_model()
    common.verify_model(model)
    x = torch.from_numpy(common.example_input())
    threads = et_rt._threadpool_get_thread_count()
    print(f"[et] backends {et_rt._get_registered_backend_names()}, threadpool {threads}")

    # _load_for_executorch_from_buffer does NOT copy or own the program bytes: keep every
    # buffer alive for as long as its module is used, or forward() reads freed memory (segfault).
    rows, mods, refs, bufs, failures = {}, {}, {}, {}, []
    sfx = "" if args.split == "dev" else f"@{args.split}"     # dev-split profiles are what QAT compares against
    for name in args.variants:
        try:
            path, buf, deleg, ref_module, seen = build(name, model, x, args.n_calib)
        except Exception as e:
            failures.append(f"{name}: lowering failed: {type(e).__name__}: {e}")
            continue
        bufs[name] = buf
        mod = et_rt._load_for_executorch_from_buffer(bufs[name])
        mods[name], refs[name] = mod, ref_module
        limit = args.portable_eval_limit if name.startswith("portable") else args.eval_limit
        acc, logits, ids = common.evaluate(lambda xb: mod.forward((torch.from_numpy(xb),))[0].numpy(),
                                           split=args.split, limit=limit)
        atomic_save_npy(run.path("profiles", f"stage4a_{name}{sfx}_logits.npy"), logits)
        atomic_write_json(run.path("profiles", f"stage4a_{name}{sfx}_ids.json"), {"ids": ids})

        # lowering check against the program's OWN reference, same sample IDs
        k = min(args.lowering_check_n or len(ids), len(ids))
        with torch.no_grad():
            own = np.concatenate([ref_module(torch.from_numpy(xb)).numpy()
                                  for xb, _ in common.iter_batches(args.split, 1, k)])
        margin = el.margin_analysis(own, logits[:k], ids[:k])
        d = np.abs(logits[:k].astype(np.float64) - own)
        rows[name] = {**acc, "size_bytes": len(buf), "delegation": deleg, "calibration_images_seen": seen,
                      "lowering_vs_own_ref": {"n": int(k), "max_abs_diff": float(d.max()),
                                              "mean_abs_diff": float(d.mean()),
                                              "top1_agreement_pct": margin["agreement_pct"], "margin": margin},
                      "_own_ref": own, "_ids": ids[:k], "_logits": logits[:k]}
        print(f"  {name:14s} top1 {acc['top1']:6.2f}% (n={acc['n']})  vs own ref agree "
              f"{margin['agreement_pct']:.2f}%  disagreements beyond noise "
              f"{len(margin['disagreements_beyond_noise'])}/{margin['n_disagree']}")

    # ---- operator probes (evidence for "it is rounding")
    probes = None
    if "xnnpack_int8" in rows:
        if args.probe and os.path.exists(args.probe):
            probes = json.loads(open(args.probe).read())
        else:
            from validation import xnnpack_probe
            probes = xnnpack_probe.main(["--out", str(run.path("profiles", "xnnpack_probe.json"))])

    # ---- contracts
    contracts = []
    for name, r in rows.items():
        own, ids, logits = r.pop("_own_ref"), r.pop("_ids"), r.pop("_logits")
        if name == "xnnpack_int8":
            expl = el.explain(r["lowering_vs_own_ref"]["margin"], probes)
            r["lowering_vs_own_ref"]["explanation"] = expl
            c = evaluate_contract("int8_backend_lowering", name, cand_logits=logits, ref_logits=own,
                                  cand_ids=ids, ref_ids=ids, explanation=expl)
        else:
            c = evaluate_contract("fp32_backend_lowering", name, cand_logits=logits, ref_logits=own,
                                  cand_ids=ids, ref_ids=ids)
        r["contract"] = c.to_dict()
        r["promotion"] = promotion_status([c])
        contracts.append(c)
        print(f"  {c.describe()}")

    # ---- common-subset paired accuracy (every program on the same images as portable)
    common_subset = None
    if "portable_fp32" in rows:
        n_c = rows["portable_fp32"]["n"]
        ids_c = json.loads(open(run.path("profiles", f"stage4a_portable_fp32{sfx}_ids.json")).read())["ids"]
        ref = common.reference_logits(args.split, ids_c)
        labels = common.load_split(args.split, n_c).y
        common_subset = {"n": n_c, "programs": {}}
        for name in rows:
            lg = np.load(run.path("profiles", f"stage4a_{name}{sfx}_logits.npy"))[:n_c]
            common_subset["programs"][name] = paired_compare(ref, lg, labels)

    # ---- latency: interleaved, same threadpool, pool of real images
    pool = [torch.from_numpy(a) for a in common.bench_inputs(32)]
    fast = {n: m for n, m in mods.items() if not n.startswith("portable")}
    lat = interleaved({n: ((lambda m: (lambda t: m.forward((t,))))(m), pool) for n, m in fast.items()},
                      BenchConfig(iters=args.iters, input_mode="pool"), rounds=args.rounds) if fast else {"variants": {}}
    if "portable_fp32" in mods:
        m = mods["portable_fp32"]
        lat["variants"]["portable_fp32"] = common.bench(lambda t: m.forward((t,)), pool[0], inputs=pool, iters=20,
                                                       sessions=1)
    for n in rows:
        rows[n]["latency"] = lat["variants"].get(n)

    def ratio(a, b):
        la, lb = rows.get(a, {}).get("latency"), rows.get(b, {}).get("latency")
        return round(la["p50_ms"] / lb["p50_ms"], 2) if la and lb else None

    speedups = {
        "delegation_portable_fp32_to_xnnpack_fp32": ratio("portable_fp32", "xnnpack_fp32"),
        "precision_xnnpack_fp32_to_xnnpack_int8": ratio("xnnpack_fp32", "xnnpack_int8"),
        "combined_portable_fp32_to_xnnpack_int8": ratio("portable_fp32", "xnnpack_int8"),
        "note": "combined mixes delegation and quantization; quote the per-mechanism ratios",
        "int8_ratio_is_validated": rows.get("xnnpack_int8", {}).get("promotion") == "validated",
    }
    print(f"[et] speedups {speedups}")

    status = "complete" if not failures else "incomplete"
    common.save_result(common.result_name("stage4a_executorch", args.split), {
        "split": args.split, "threadpool_threads": threads, "n_calib_requested": args.n_calib,
        "variants": rows, "speedups": speedups, "common_subset": common_subset, "operator_probes": probes,
        "latency_method": "XNNPACK programs interleaved; portable timed separately (20 calls) because it is ~100x slower",
    }, status=status, failures=failures)


if __name__ == "__main__":
    main()
