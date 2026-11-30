"""Compiler passes: legality, numerical equivalence vs ONNX Runtime (ORT optimizer disabled), unsupported patterns."""
import numpy as np
import pytest

onnx = pytest.importorskip("onnx")
ort = pytest.importorskip("onnxruntime")
from onnx import TensorProto, helper, numpy_helper  # noqa: E402

from compiler.graph_ir import from_onnx, intermediate_bytes, to_onnx  # noqa: E402
from compiler.pass_manager import numeric_check, run_passes  # noqa: E402
from compiler.passes import conv_bn_fold, constant_fold, dead_code_elimination, operator_fusion  # noqa: E402
from compiler.verifier import VerificationError, verify  # noqa: E402

RNG = np.random.default_rng(0)


def _mk(g, **kw):
    m = helper.make_model(g, **kw)
    m.ir_version = 9          # onnx 1.23 defaults to IR 14; ORT 1.29/1.30 reads up to 13
    return m


def conv_bn_model(cin=8, cout=8, groups=1, bias=True, var=None, k=3, extra_consumer=False, bn_output_graph=False,
                  training_mode=0):
    W = RNG.normal(size=(cout, cin // groups, k, k)).astype(np.float32)
    inits = [numpy_helper.from_array(W, "W")]
    conv_in = ["x", "W"]
    if bias:
        inits.append(numpy_helper.from_array(RNG.normal(size=cout).astype(np.float32), "b"))
        conv_in.append("b")
    v = np.abs(RNG.normal(size=cout)).astype(np.float32) + 0.1 if var is None else np.asarray(var, np.float32)
    for name, arr in (("gamma", RNG.normal(size=cout)), ("beta", RNG.normal(size=cout)),
                      ("mean", RNG.normal(size=cout)), ("var", v)):
        inits.append(numpy_helper.from_array(np.asarray(arr, np.float32), name))
    nodes = [helper.make_node("Conv", conv_in, ["c"], pads=[1, 1, 1, 1] if k == 3 else [0, 0, 0, 0], group=groups,
                              name="conv"),
             helper.make_node("BatchNormalization", ["c", "gamma", "beta", "mean", "var"], ["y"], epsilon=1e-5,
                              name="bn", **({"training_mode": 1} if training_mode else {}))]
    outs = [helper.make_tensor_value_info("y", TensorProto.FLOAT, [2, cout, 6, 6])]
    if extra_consumer:
        nodes.append(helper.make_node("Relu", ["c"], ["r"], name="relu"))
        outs.append(helper.make_tensor_value_info("r", TensorProto.FLOAT, [2, cout, 6, 6]))
    g = helper.make_graph(nodes, "g", [helper.make_tensor_value_info("x", TensorProto.FLOAT, [2, cin, 6, 6])], outs, inits)
    return _mk(g, opset_imports=[helper.make_opsetid("", 17)])


def feed(cin=8):
    return [{"x": RNG.normal(size=(2, cin, 6, 6)).astype(np.float32)} for _ in range(3)]


@pytest.mark.parametrize("cin,cout,groups,bias", [(8, 8, 1, True), (8, 16, 1, False), (8, 8, 8, True),
                                                  (8, 8, 8, False), (8, 12, 2, True), (3, 5, 1, True)])
def test_bn_fold_equivalent(cin, cout, groups, bias):
    m = conv_bn_model(cin, cout, groups, bias)
    g, st = conv_bn_fold.run(from_onnx(m))
    verify(g)
    assert st["changed"] == 1 and [n.op for n in g.nodes] == ["Conv"]
    assert numeric_check(m, to_onnx(g), feed(cin), atol=1e-4, rtol=1e-4)["ok"]


def test_bn_fold_tiny_and_zero_variance():
    m = conv_bn_model(var=np.array([0, 1e-12, 1e-6, 1, 0, 2, 3, 0], np.float32))
    g, st = conv_bn_fold.run(from_onnx(m))
    assert st["changed"] == 1
    assert numeric_check(m, to_onnx(g), feed(), atol=1e-3, rtol=1e-4)["ok"]


def test_bn_fold_rejects_negative_variance():
    m = conv_bn_model(var=np.full(8, -1.0, np.float32))
    g, st = conv_bn_fold.run(from_onnx(m))
    assert st["changed"] == 0 and st["skipped"] == {"non_positive_variance": 1}


def test_bn_fold_rejects_observable_conv_output():
    g, st = conv_bn_fold.run(from_onnx(conv_bn_model(extra_consumer=True)))
    assert st["changed"] == 0 and "conv_output_shared_or_observable" in st["skipped"]


def test_bn_fold_shared_weight_not_corrupted():
    """Two convs share W; only one is followed by BN. The other must keep the original weights."""
    m = conv_bn_model()
    g = from_onnx(m)
    from compiler.graph_ir import Node
    g.nodes.append(Node("Conv", ["x", "W"], ["c2"], {"pads": [1, 1, 1, 1]}, "conv2"))
    g.outputs.append(helper.make_tensor_value_info("c2", TensorProto.FLOAT, [2, 8, 6, 6]))
    orig = to_onnx(g)
    g2, st = conv_bn_fold.run(g)
    assert st["changed"] == 1
    assert numeric_check(orig, to_onnx(g2), feed())["ok"]


def test_constant_fold_and_dce():
    a = numpy_helper.from_array(np.arange(6, dtype=np.float32).reshape(2, 3), "a")
    shape = numpy_helper.from_array(np.array([3, 2], np.int64), "shape")
    nodes = [helper.make_node("Add", ["a", "a"], ["a2"]),
             helper.make_node("Reshape", ["a2", "shape"], ["a3"]),
             helper.make_node("Transpose", ["a3"], ["a4"], perm=[1, 0]),
             helper.make_node("Mul", ["x", "a4"], ["y"]),
             helper.make_node("Neg", ["x"], ["dead"]),                     # unused branch
             helper.make_node("RandomNormal", [], ["rnd"], shape=[2, 3]),  # nondeterministic: never folded
             helper.make_node("Add", ["y", "rnd"], ["z"])]
    g = helper.make_graph(nodes, "g", [helper.make_tensor_value_info("x", TensorProto.FLOAT, [2, 3])],
                          [helper.make_tensor_value_info("y", TensorProto.FLOAT, [2, 3]),
                           helper.make_tensor_value_info("z", TensorProto.FLOAT, [2, 3])], [a, shape])
    m = _mk(g, opset_imports=[helper.make_opsetid("", 17)])
    ir, st = constant_fold.run(from_onnx(m))
    assert st["changed"] == 3
    assert [n.op for n in ir.nodes] == ["Mul", "Neg", "RandomNormal", "Add"]
    ir, st = dead_code_elimination.run(ir)
    assert st["changed"] == 1 and "Neg" not in [n.op for n in ir.nodes]
    x = {"x": RNG.normal(size=(2, 3)).astype(np.float32)}
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    a_out = ort.InferenceSession(m.SerializeToString(), so).run(["y"], x)[0]
    b_out = ort.InferenceSession(to_onnx(ir).SerializeToString(), so).run(["y"], x)[0]
    assert np.allclose(a_out, b_out)


def test_dce_keeps_multiple_outputs_and_shared_tensors():
    nodes = [helper.make_node("Relu", ["x"], ["r"]), helper.make_node("Neg", ["r"], ["n"]),
             helper.make_node("Abs", ["r"], ["ab"]), helper.make_node("Exp", ["x"], ["unused"])]
    g = helper.make_graph(nodes, "g", [helper.make_tensor_value_info("x", TensorProto.FLOAT, [3])],
                          [helper.make_tensor_value_info("n", TensorProto.FLOAT, [3]),
                           helper.make_tensor_value_info("ab", TensorProto.FLOAT, [3])])
    ir, st = dead_code_elimination.run(from_onnx(_mk(g)))
    assert st["changed"] == 1 and [n.op for n in ir.nodes] == ["Relu", "Neg", "Abs"]


@pytest.mark.parametrize("act", ["Relu", "Clip", "Sigmoid"])
def test_conv_activation_fusion(act):
    W = numpy_helper.from_array(RNG.normal(size=(4, 4, 3, 3)).astype(np.float32), "W")
    inits = [W, numpy_helper.from_array(np.array(0, np.float32), "lo"), numpy_helper.from_array(np.array(6, np.float32), "hi")]
    act_node = (helper.make_node("Clip", ["c", "lo", "hi"], ["y"]) if act == "Clip" else helper.make_node(act, ["c"], ["y"]))
    g = helper.make_graph([helper.make_node("Conv", ["x", "W"], ["c"], pads=[1, 1, 1, 1]), act_node], "g",
                          [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4, 5, 5])],
                          [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4, 5, 5])], inits)
    m = _mk(g, opset_imports=[helper.make_opsetid("", 17)])
    ir, st = operator_fusion.run(from_onnx(m))
    assert st["changed"] == 1 and [n.op for n in ir.nodes] == ["FusedConv"]
    assert numeric_check(m, to_onnx(ir), [{"x": RNG.normal(size=(1, 4, 5, 5)).astype(np.float32) * 3}])["ok"]
    assert intermediate_bytes(ir)["intermediate_tensors"] < intermediate_bytes(from_onnx(m))["intermediate_tensors"]


def test_fusion_skips_dynamic_clip_and_shared_output():
    W = numpy_helper.from_array(RNG.normal(size=(4, 4, 1, 1)).astype(np.float32), "W")
    nodes = [helper.make_node("Conv", ["x", "W"], ["c"]), helper.make_node("Clip", ["c", "lo_in", ""], ["y"]),
             helper.make_node("Conv", ["x", "W"], ["c2"]), helper.make_node("Relu", ["c2"], ["y2"]),
             helper.make_node("Neg", ["c2"], ["y3"])]
    g = helper.make_graph(nodes, "g", [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4, 3, 3]),
                                       helper.make_tensor_value_info("lo_in", TensorProto.FLOAT, [])],
                          [helper.make_tensor_value_info(n, TensorProto.FLOAT, [1, 4, 3, 3]) for n in ("y", "y2", "y3")], [W])
    ir, st = operator_fusion.run(from_onnx(_mk(g, opset_imports=[helper.make_opsetid("", 17)])))
    assert st["changed"] == 0
    assert st["skipped"] == {"clip_bounds_dynamic": 1, "conv_output_shared": 1}


def test_verifier_catches_ssa_and_undefined():
    g = from_onnx(conv_bn_model())
    g.nodes[1].outputs = ["c"]                                   # redefine c
    with pytest.raises(VerificationError, match="defined twice"):
        verify(g, check_onnx=False)
    g = from_onnx(conv_bn_model())
    g.nodes[1].inputs[0] = "nope"
    with pytest.raises(VerificationError, match="before definition"):
        verify(g, check_onnx=False)


@pytest.mark.needs_torch
def test_full_pipeline_on_mobilenet_v2_with_bn(tmp_path):
    torch = pytest.importorskip("torch")
    tv = pytest.importorskip("torchvision")
    torch.manual_seed(0)
    m = tv.models.mobilenet_v2(weights=None).eval()
    for mod in m.modules():                    # non-trivial BN statistics, otherwise folding is ~identity
        if isinstance(mod, torch.nn.BatchNorm2d):
            mod.running_mean.normal_(0, 0.5)
            mod.running_var.uniform_(0.2, 2.0)
            mod.weight.data.normal_(1, 0.3)
            mod.bias.data.normal_(0, 0.3)
    p = tmp_path / "mnv2_bn.onnx"
    torch.onnx.export(m, (torch.randn(1, 3, 224, 224),), str(p), dynamo=False, opset_version=17,
                      training=torch.onnx.TrainingMode.PRESERVE, do_constant_folding=False,
                      input_names=["image"], output_names=["logits"])
    orig = onnx.load(str(p))
    g, results = run_passes(from_onnx(orig), dump_dir=tmp_path / "ir")
    by = {r.name: r.changed for r in results}
    ops = [n.op for n in g.nodes]
    assert by["conv_bn_fold"] == 52 and "BatchNormalization" not in ops
    assert by["fuse_conv_act"] == 35 and ops.count("FusedConv") == 35
    assert "Identity" not in ops
    feeds = [{"image": RNG.normal(size=(1, 3, 224, 224)).astype(np.float32)} for _ in range(2)]
    chk = numeric_check(orig, to_onnx(g), feeds, atol=1e-3, rtol=1e-3)
    assert chk["ok"], chk
    assert (tmp_path / "ir" / "03_conv_bn_fold.ir").exists()


def _pw_dw_pw_model():
    """expand pointwise -> Clip(0,6) -> depthwise 3x3 -> Clip(0,6) -> project pointwise, with uneven channel ranges."""
    W1 = (RNG.normal(size=(8, 4, 1, 1)) * np.geomspace(0.01, 5, 8).reshape(-1, 1, 1, 1)).astype(np.float32)
    W2 = (RNG.normal(size=(8, 1, 3, 3)) * np.geomspace(3, 0.05, 8).reshape(-1, 1, 1, 1)).astype(np.float32)
    W3 = RNG.normal(size=(6, 8, 1, 1)).astype(np.float32)
    inits = [numpy_helper.from_array(a, n) for a, n in ((W1, "W1"), (W2, "W2"), (W3, "W3"))] + [
        numpy_helper.from_array(RNG.normal(size=8).astype(np.float32), "b1"),
        numpy_helper.from_array(RNG.normal(size=8).astype(np.float32), "b2"),
        numpy_helper.from_array(np.array(0, np.float32), "lo"), numpy_helper.from_array(np.array(6, np.float32), "hi")]
    nodes = [helper.make_node("Conv", ["x", "W1", "b1"], ["c1"], name="expand"),
             helper.make_node("Clip", ["c1", "lo", "hi"], ["a1"], name="r1"),
             helper.make_node("Conv", ["a1", "W2", "b2"], ["c2"], pads=[1, 1, 1, 1], group=8, name="dw"),
             helper.make_node("Clip", ["c2", "lo", "hi"], ["a2"], name="r2"),
             helper.make_node("Conv", ["a2", "W3"], ["y"], name="project")]
    g = helper.make_graph(nodes, "g", [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4, 6, 6])],
                          [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 6, 6, 6])], inits)
    return _mk(g, opset_imports=[helper.make_opsetid("", 17)])


def test_cle_exact_preserves_function_and_equalizes():
    from compiler.passes import cross_layer_equalization as cle
    m = _pw_dw_pw_model()
    g, st = cle.run(from_onnx(m))
    g.toposort()
    verify(g)
    assert st["changed"] == 2 and st["activations_rewritten"] == 2 and st["pairs_depthwise"] == 1
    feeds = [{"x": (RNG.normal(size=(1, 4, 6, 6)) * 3).astype(np.float32)} for _ in range(4)]
    assert numeric_check(m, to_onnx(g), feeds, atol=1e-4, rtol=1e-4)["ok"]     # ReLU6 kept exact via Relu+Min
    convs = {n.name: n for n in g.nodes if n.op == "Conv"}
    W1, W2 = g.consts[convs["expand"].inputs[1]], g.consts[convs["dw"].inputs[1]]
    r1, r2 = np.abs(W1.reshape(8, -1)).max(1), np.abs(W2.reshape(8, -1)).max(1)
    before = np.abs(numpy_helper.to_array(m.graph.initializer[0]).reshape(8, -1)).max(1)
    assert (r1.max() / r1.min()) < (before.max() / before.min())                # per-channel spread reduced


def test_cle_relu_variant_changes_function():
    from compiler.passes import cross_layer_equalization as cle
    m = _pw_dw_pw_model()
    g, st = cle.run(from_onnx(m), relu6="relu")
    assert "Min" not in [n.op for n in g.nodes] and st["relu6_mode"] == "relu"
    feeds = [{"x": (RNG.normal(size=(1, 4, 6, 6)) * 20).astype(np.float32)}]   # large inputs hit the 6 ceiling
    assert not numeric_check(m, to_onnx(g), feeds, atol=1e-4, rtol=1e-4)["ok"]
