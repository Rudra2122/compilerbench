"""Quantization-aware training on the ExecuTorch / XNNPACK path (PT2E QAT).

Same quantizer as stage 4a's PTQ program (XNNPACKQuantizer, per-channel symmetric
int8 weights, int8 activations), but with fake-quant inserted during fine-tuning,
so the comparison PTQ vs QAT isolates training. Recipe:

  1. torch.export with a dynamic batch dim, prepare_qat_pt2e
  2. fine-tune on the cached `qat_train` split (Imagenette train minus the calibration
     images; build with `data_prep.py --n-qat-per-class 200`), SGD + momentum, cosine LR,
     horizontal-flip augmentation, cross-entropy on the 1000-way head
  3. at --freeze-bn-frac of training: switch BN to running statistics
     (move_exported_model_to_eval) and keep training; at --freeze-observer-frac: stop
     updating quantization ranges (disable_observer)
  4. convert_pt2e, lower to XNNPACK, evaluate on the dev split with the same contracts,
     paired against the fp32 reference AND against stage 4a's PTQ int8 program on the
     same sample IDs

Device: cpu (M3: slow but works), mps (fake-quant op coverage on MPS varies; falls
back to cpu if the first step fails), cuda (Colab A100: `--device cuda`).
The pretrained weights saw ImageNet train, and Imagenette train is a subset of it,
so QAT here fine-tunes on data the model has already seen. That is normal for QAT
recovery, and it is why the evaluation is on val/holdout, never on train.

    python -m quantization.qat --steps 1500 --batch 32 --device cpu
    python -m quantization.qat --fp32-control --device mps     # same recipe, no fake-quant
    python -m quantization.qat --compare-only                  # QAT vs control from saved logits

Why the control exists. The first M3 run reported QAT at 98.7% top-1, +19.9 pp over the
fp32 model. That is not a quantization result. Fine-tuning the 1000-way head on images
from only 10 classes teaches the model that the other 990 classes never occur; its
top-1 among 1000 classes jumps whatever the precision. The quantization effect is QAT
vs the SAME recipe trained in fp32 (`--fp32-control`), on the same images. The report
also gives every model's top-1 restricted to the 10 Imagenette logits, which removes the
990-class prior from the comparison with the untrained fp32 and PTQ models.
"""
from __future__ import annotations

import argparse
import json
import math
import time

import numpy as np


def main(argv=None):
    import torch
    import torch.nn.functional as F
    from executorch.backends.xnnpack.partition.xnnpack_partitioner import XnnpackPartitioner
    from executorch.backends.xnnpack.quantizer.xnnpack_quantizer import (XNNPACKQuantizer,
                                                                         get_symmetric_quantization_config)
    from executorch.exir import to_edge_transform_and_lower
    from executorch.extension.pybindings import portable_lib as et_rt
    from torchao.quantization import pt2e as P
    from torchao.quantization.pt2e.quantize_pt2e import convert_pt2e, prepare_qat_pt2e

    import common
    from orchestration.atomic import atomic_save_npy, atomic_write_bytes, atomic_write_json
    from orchestration.dataset import validate_count
    from stage4a_executorch import delegation_summary
    from validation.accuracy_stats import paired_compare
    from validation.contracts import evaluate_contract, promotion_status

    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--weight-decay", type=float, default=0.0)
    ap.add_argument("--freeze-bn-frac", type=float, default=0.5)
    ap.add_argument("--freeze-observer-frac", type=float, default=0.75)
    ap.add_argument("--device", default="cpu", choices=["cpu", "mps", "cuda"])
    ap.add_argument("--split", default="dev", choices=["dev", "test", "holdout"])
    ap.add_argument("--eval-limit", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--fp32-control", action="store_true",
                    help="train the identical recipe without fake-quant (the baseline QAT must be compared with)")
    ap.add_argument("--compare-only", action="store_true",
                    help="no training: compare saved QAT / control / PTQ / fp32 logits")
    args = ap.parse_args(argv)
    for k in ("steps", "batch"):
        validate_count(k, getattr(args, k), allow_none=False)
    validate_count("eval_limit", args.eval_limit)

    run = common.run()
    run.load_stage_result("stage2a_onnx")
    if args.compare_only:
        return compare(run, args.split, args.eval_limit)
    train = common.load_split("qat_train")
    model = common.get_model()
    common.verify_model(model)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)

    x_ex = torch.from_numpy(common.normalize(np.asarray(train.x[:args.batch])))
    B = torch.export.Dim("batch", min=1, max=4096)
    ep = torch.export.export(model.train(), (x_ex,), dynamic_shapes={"x": {0: B}})
    if args.fp32_control:
        pm = ep.module()                                  # identical graph and loop, no fake-quant
    else:
        q = XNNPACKQuantizer().set_global(get_symmetric_quantization_config(is_per_channel=True, is_qat=True))
        pm = prepare_qat_pt2e(ep.module(), q)

    dev = torch.device(args.device)
    try:
        pm.to(dev)
        _ = pm(x_ex[:2].to(dev))
    except Exception as e:
        print(f"[qat] {args.device} failed ({type(e).__name__}: {e}); falling back to cpu")
        dev = torch.device("cpu")
        pm.to(dev)
    opt = torch.optim.SGD(pm.parameters(), lr=args.lr, momentum=0.9, weight_decay=args.weight_decay)
    n = len(train)
    freeze_bn = int(args.freeze_bn_frac * args.steps)
    freeze_obs = int(args.freeze_observer_frac * args.steps)
    log, t0 = [], time.time()
    for step in range(args.steps):
        if step == freeze_bn:
            P.move_exported_model_to_eval(pm)            # BN uses running stats from here on
        if step == freeze_obs and not args.fp32_control:
            pm.apply(P.disable_observer)                 # quantization ranges fixed from here on
        idx = rng.choice(n, size=min(args.batch, n), replace=False)
        xb = common.normalize(np.asarray(train.x[np.sort(idx)]))
        yb = train.y[np.sort(idx)]
        flip = rng.random(len(xb)) < 0.5
        xb[flip] = xb[flip][..., ::-1]
        lr = args.lr * 0.5 * (1 + math.cos(math.pi * step / args.steps))
        for gparam in opt.param_groups:
            gparam["lr"] = lr
        out = pm(torch.from_numpy(np.ascontiguousarray(xb)).to(dev))
        loss = F.cross_entropy(out, torch.from_numpy(yb).to(dev))
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % 25 == 0 or step == args.steps - 1:
            acc = float((out.argmax(1).cpu().numpy() == yb).mean())
            log.append({"step": step, "loss": float(loss), "batch_top1": acc, "lr": lr, "t_s": time.time() - t0})
            print(f"[qat] step {step:5d} loss {float(loss):.4f} batch top1 {acc * 100:5.1f}% lr {lr:.2e}")

    P.move_exported_model_to_eval(pm)
    pm.to("cpu")
    if args.fp32_control:
        with torch.no_grad():
            res, logits, ids = common.evaluate(lambda xb: pm(torch.from_numpy(xb)).numpy(),
                                               split=args.split, limit=args.eval_limit)
        atomic_save_npy(run.path("profiles", f"qat_fp32_control_{args.split}_logits.npy"), logits)
        atomic_write_json(run.path("profiles", f"qat_fp32_control_{args.split}_ids.json"), {"ids": ids})
        print(f"[qat-control] fp32 fine-tuned top1 {res['top1']:.2f}%  vs untrained fp32 {res['vs_fp32']['delta_pp']:+.2f} pp")
        common.save_result(common.result_name("quant_qat_fp32_control", args.split), {
            "config": vars(args), "device_used": str(dev), "train_images": len(train), "training_log": log, **res,
            "note": "same recipe as QAT without fake-quant: the baseline that isolates the quantization effect"})
        compare(run, args.split, args.eval_limit)
        return
    cm = convert_pt2e(pm)
    x1 = torch.from_numpy(common.example_input())
    edge = to_edge_transform_and_lower(torch.export.export(cm, (x1,)), partitioner=[XnnpackPartitioner()])
    deleg = delegation_summary(edge)
    buf = bytes(edge.to_executorch().buffer)          # must outlive `mod`
    atomic_write_bytes(run.art("mobilenet_v2_xnnpack_int8_qat.pte"), buf)
    mod = et_rt._load_for_executorch_from_buffer(buf)
    res, logits, ids = common.evaluate(lambda xb: mod.forward((torch.from_numpy(xb),))[0].numpy(),
                                       split=args.split, limit=args.eval_limit)
    atomic_save_npy(run.path("profiles", f"qat_{args.split}_logits.npy"), logits)
    atomic_write_json(run.path("profiles", f"qat_{args.split}_ids.json"), {"ids": ids})
    ref = common.reference_logits(args.split, ids)
    labels = common.load_split(args.split, args.eval_limit).y
    contract = evaluate_contract("int8_quantization", "xnnpack_int8_qat", cand_logits=logits, ref_logits=ref,
                                 cand_ids=ids, ref_ids=ids, ref_top1=res["vs_fp32"]["base_top1"],
                                 cand_top1=res["top1"], paired=res["vs_fp32"])
    vs_ptq = None
    try:
        ptq_ids = json.loads(open(run.path("profiles", "stage4a_xnnpack_int8_ids.json")).read())["ids"]
        ptq = np.load(run.path("profiles", "stage4a_xnnpack_int8_logits.npy"))
        pos = {s: i for i, s in enumerate(ptq_ids)}
        common_ids = [i for i in ids if i in pos]
        if common_ids:
            sel = [ids.index(i) for i in common_ids]
            vs_ptq = paired_compare(ptq[[pos[i] for i in common_ids]], logits[sel], labels[sel])
    except FileNotFoundError:
        pass
    print(f"[qat] top1 {res['top1']:.2f}%  vs fp32 {res['vs_fp32']['delta_pp']:+.2f} pp "
          f"{res['vs_fp32']['delta_ci95_pp']}  {contract.describe()}")
    if vs_ptq:
        print(f"[qat] vs PTQ int8 (same images): {vs_ptq['delta_pp']:+.2f} pp {vs_ptq['delta_ci95_pp']}, "
              f"McNemar p={vs_ptq['mcnemar_p']:.3g}")
    common.save_result(common.result_name("quant_qat", args.split), {
        "config": vars(args), "device_used": str(dev), "train_images": len(train), "training_log": log,
        "delegation": deleg, **res, "contract": contract.to_dict(), "promotion": promotion_status([contract]),
        "vs_ptq_xnnpack_int8": vs_ptq,
        "note": ("QAT fine-tunes the 1000-way head on 10-class data, so its 1000-way top-1 vs the untrained "
                 "fp32 model mostly measures the learned 10-class prior, not quantization. Quote "
                 "quant_qat_comparison (QAT vs the fp32 control) instead.")})
    compare(run, args.split, args.eval_limit)


def _restrict(logits: np.ndarray, keep: list[int]) -> np.ndarray:
    """Logits with every class outside `keep` pushed far below: argmax is over `keep` only."""
    out = np.full_like(logits, -1e9)
    out[:, keep] = logits[:, keep]
    return out


def compare(run, split: str, limit=None) -> dict | None:
    """QAT vs its fp32 control (the quantization effect), plus 10-class-restricted top-1 for all models.

    Uses logits already saved by stage 4a (PTQ), QAT and the control, aligned by sample ID."""
    import common
    from orchestration.dataset import IMAGENETTE_TO_IMAGENET
    from validation.accuracy_stats import paired_compare

    def load(stem):
        lp, ip = run.path("profiles", f"{stem}_logits.npy"), run.path("profiles", f"{stem}_ids.json")
        try:
            lg = np.load(lp)
        except FileNotFoundError:
            return None
        try:
            ids = json.loads(open(ip).read())["ids"]
        except FileNotFoundError:
            ids = common.load_split(split, limit).ids     # older runs: evaluate() returns split order
        if len(ids) != len(lg):
            raise ValueError(f"{stem}: {len(ids)} ids vs {len(lg)} logit rows")
        return dict(zip(ids, lg))

    models = {"qat_int8": load(f"qat_{split}"), "fp32_control": load(f"qat_fp32_control_{split}"),
              "ptq_int8": load("stage4a_xnnpack_int8") if split == "dev" else None}
    models = {k: v for k, v in models.items() if v}
    if "qat_int8" not in models:
        print("[qat-compare] no QAT logits yet")
        return None
    s = common.load_split(split, limit)
    lab = dict(zip(s.ids, s.y))
    ids = [i for i in s.ids if all(i in m for m in models.values())]
    ref = common.reference_logits(split, ids)
    y = np.array([lab[i] for i in ids])
    keep = sorted(set(IMAGENETTE_TO_IMAGENET.values()))
    M = {"fp32_pretrained": ref, **{k: np.stack([v[i] for i in ids]) for k, v in models.items()}}
    out = {"split": split, "n": len(ids),
           "top1_1000way": {k: float((v.argmax(1) == y).mean() * 100) for k, v in M.items()},
           "top1_10way": {k: float((_restrict(v, keep).argmax(1) == y).mean() * 100) for k, v in M.items()}}
    if "fp32_control" in M:
        out["quantization_effect_qat_vs_fp32_control"] = paired_compare(M["fp32_control"], M["qat_int8"], y)
        out["quantization_effect_qat_vs_fp32_control_10way"] = paired_compare(
            _restrict(M["fp32_control"], keep), _restrict(M["qat_int8"], keep), y)
    if "ptq_int8" in M:
        out["qat_vs_ptq_10way"] = paired_compare(_restrict(M["ptq_int8"], keep), _restrict(M["qat_int8"], keep), y)
    out["note"] = ("1000-way top-1 of fine-tuned models is inflated by the 10-class prior they learn. The "
                   "quantization effect is QAT vs fp32_control (same recipe, same images). 10-way top-1 "
                   "compares all models with the 990-class prior removed.")
    print("[qat-compare] top-1 1000-way " + ", ".join(f"{k} {v:.2f}%" for k, v in out["top1_1000way"].items()))
    print("[qat-compare] top-1 10-way   " + ", ".join(f"{k} {v:.2f}%" for k, v in out["top1_10way"].items()))
    e = out.get("quantization_effect_qat_vs_fp32_control")
    if e:
        print(f"[qat-compare] quantization effect (QAT int8 - fp32 control): {e['delta_pp']:+.2f} pp "
              f"{e['delta_ci95_pp']}, agreement {e['prediction_agreement_pct']:.1f}%, McNemar p={e['mcnemar_p']:.3g}")
    else:
        print("[qat-compare] no fp32 control yet: run `python -m quantization.qat --fp32-control`")
    common.save_result(common.result_name("quant_qat_comparison", split), out)
    return out


if __name__ == "__main__":
    main()
