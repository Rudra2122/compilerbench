"""Stage 2a: fp32 reference + ONNX export of MobileNetV2.

Produces what every later stage is measured against, inside the current run:
  reference/fp32_<split>_logits.npy  PyTorch fp32 logits + sample IDs, hashed into the run manifest
  models/mobilenet_v2.onnx           fp32 ONNX, checked by the fp32_export contract

Exported with the torch.export-based ONNX exporter (dynamo=True), which constant-
folds BatchNorm into the preceding Conv (52 Conv, 0 BatchNorm). BN must be folded
before weights are quantized, or the scale is computed on the wrong tensor.
compiler/passes/conv_bn_fold.py reimplements that fold independently.

    python stage2a_onnx.py                 # dev split reference
    CB_FINAL_EVAL=1 python stage2a_onnx.py # also the locked test split
"""
import argparse
from collections import Counter

import numpy as np

import common
from backends.ort_session import SessionConfig, make_session
from orchestration.dataset import test_access_allowed
from validation.contracts import evaluate_contract, promotion_status


def main(argv=None):
    import onnx
    import torch

    ap = argparse.ArgumentParser()
    ap.add_argument("--iters", type=int, default=300)
    ap.add_argument("--sessions", type=int, default=3)
    args = ap.parse_args(argv)

    run = common.run()
    model = common.get_model()
    common.verify_model(model)
    splits = ["dev"] + ([p for p in ("test", "holdout") if p in common.cache_splits()] if test_access_allowed() else [])

    # ---- fp32 PyTorch reference, saved by sample ID
    torch_res = {}
    for split in splits:
        with torch.no_grad():
            res, logits, ids = common.evaluate(lambda x: model(torch.from_numpy(x)).numpy(), split=split,
                                               reference=False)
        run.save_reference(split, logits, ids)
        torch_res[split] = res
        print(f"[fp32 torch] {split}: top1 {res['top1']:.2f}% (95% CI {res['top1_ci95'][0]:.1f}-"
              f"{res['top1_ci95'][1]:.1f}) on {res['n']} imgs")

    x0 = torch.from_numpy(common.example_input())
    pool = [torch.from_numpy(x) for x in common.bench_inputs(32)]
    with torch.no_grad():
        lat_torch = common.bench(lambda x: model(x), x0, inputs=pool, iters=args.iters, sessions=args.sessions)

    # ---- ONNX export
    path = run.art("mobilenet_v2.onnx")
    torch.onnx.export(model, (x0,), path, input_names=[common.INPUT_NAME], output_names=[common.OUTPUT_NAME],
                      opset_version=18, dynamo=True, external_data=False)
    g = onnx.load(path)
    onnx.checker.check_model(g)
    ops = dict(Counter(n.op_type for n in g.graph.node))
    print(f"[onnx] ops: {ops}")

    cfg = SessionConfig(opt_level="all", intra_op_threads=1)
    sess = make_session(path, cfg)
    onnx_res, onnx_logits, ids = common.evaluate(lambda x: sess.run(None, {common.INPUT_NAME: x})[0], split="dev")
    ref = run.load_reference("dev", ids)
    contract = evaluate_contract("fp32_export", "onnx_fp32", cand_logits=onnx_logits, ref_logits=ref,
                                 cand_ids=ids, ref_ids=ids)
    print(f"[onnx fp32] top1 {onnx_res['top1']:.2f}%  max|dlogit| {onnx_res['logit_max_abs_diff']:.2e}  "
          f"{contract.describe()}")

    status = "complete" if contract.passed else "failed"
    common.save_result("stage2a_onnx", {
        "model": common.MODEL_ID,
        "torch_fp32": {**torch_res, "latency": lat_torch},
        "onnx_fp32": {**onnx_res, "ops": ops, "session_config": cfg.describe()},
        "contracts": [contract.to_dict()],
        "promotion": promotion_status([contract]),
    }, status=status, failures=[] if contract.passed else [contract.describe()])
    if not contract.passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
