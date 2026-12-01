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
    from orchestration.atomic import atomic_save_npy, atomic_write_bytes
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
    args = ap.parse_args(argv)
    for k in ("steps", "batch"):
        validate_count(k, getattr(args, k), allow_none=False)
    validate_count("eval_limit", args.eval_limit)

    run = common.run()
    run.load_stage_result("stage2a_onnx")
    train = common.load_split("qat_train")
    model = common.get_model()
    common.verify_model(model)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)

    x_ex = torch.from_numpy(common.normalize(np.asarray(train.x[:args.batch])))
    B = torch.export.Dim("batch", min=1, max=4096)
    ep = torch.export.export(model.train(), (x_ex,), dynamic_shapes={"x": {0: B}})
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
        if step == freeze_obs:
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
        "note": "QAT fine-tunes on Imagenette train (a subset of ImageNet train the weights already saw)"})


if __name__ == "__main__":
    main()
