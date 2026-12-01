"""LLM workload: math, Ollama client against a fake server, and the MLX backend end to end on a
tiny randomly initialized Qwen2-architecture model built locally (so no download is needed).
Timings from the tiny model are meaningless; the test checks the code path and the contracts."""
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import numpy as np
import pytest

from workloads.llm import bench
from workloads.llm.backends import GenResult, OllamaBackend


def test_bandwidth_utilization_math():
    r = bench.bandwidth_utilization(weight_bytes=500e6, kv_bytes=10e6, decode_tps=100, measured_peak_gbs=60)
    assert r["achieved_gbs"] == pytest.approx(51.0)
    assert r["pct_of_measured_peak"] == pytest.approx(85.0)
    assert r["pct_of_theoretical"] == pytest.approx(100 * 51 / 102.4)
    assert bench.bandwidth_utilization(None, 0, 10) is None


def test_kv_bytes_qwen05():
    arch = {"num_hidden_layers": 24, "num_attention_heads": 14, "num_key_value_heads": 2, "hidden_size": 896}
    assert bench.kv_bytes_per_token(arch, 1000) == 2 * 24 * 2 * 64 * 1000 * 2
    assert bench.kv_bytes_per_token({}, 10) is None


def test_token_agreement():
    a = bench.token_agreement([1, 2, 3, 4], [1, 2, 9, 4])
    assert a == {"compared": 4, "match_frac": 0.75, "identical_prefix_tokens": 2}


def test_genresult_rates():
    g = GenResult(100, 11, 0.5, 1.0, [], "", None, "x")
    assert g.prefill_tps == 200 and g.decode_tps == 10


class _Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, obj):
        b = json.dumps(obj).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def do_GET(self):
        self._send({"models": [{"name": "qwen2.5:0.5b", "size": 397_821_319, "details": {"quantization_level": "Q4_K_M"}}]})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if not body.get("prompt"):
            return self._send({"load_duration": 1_200_000_000})
        assert body["options"]["temperature"] == 0 and body["raw"] is True
        self._send({"response": "ok", "prompt_eval_count": 120, "prompt_eval_duration": 60_000_000,
                    "eval_count": 101, "eval_duration": 1_010_000_000})


def test_ollama_backend_against_fake_server():
    srv = HTTPServer(("127.0.0.1", 0), _Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        b = OllamaBackend(f"http://127.0.0.1:{srv.server_port}")
        info = b.load("qwen2.5:0.5b")
        assert info.weight_bytes == 397_821_319
        g = b.generate("hello " * 90, 101)
        assert g.prompt_tokens == 120 and g.generated_tokens == 101
        assert g.ttft_s == pytest.approx(0.06 + 0.01)                 # prompt eval + one token
        assert g.decode_tps == pytest.approx(100 / 1.0)
        assert "server-side" in g.boundary
        with pytest.raises(RuntimeError, match="not pulled"):
            b.load("llama3:70b")
    finally:
        srv.shutdown()


@pytest.fixture(scope="module")
def tiny_model_dir(tmp_path_factory):
    mx = pytest.importorskip("mlx.core")
    pytest.importorskip("mlx_lm")
    tf = pytest.importorskip("transformers")
    tk = pytest.importorskip("tokenizers")
    from mlx.utils import tree_flatten
    from mlx_lm.models import qwen2
    d = tmp_path_factory.mktemp("tiny_qwen2")
    corpus = ["the quick brown fox jumps over the lazy dog " * 20, "compiler bench measures latency and energy " * 20]
    tok = tk.Tokenizer(tk.models.BPE(unk_token="<unk>"))
    tok.pre_tokenizer = tk.pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = tk.decoders.ByteLevel()
    tok.train_from_iterator(corpus, tk.trainers.BpeTrainer(vocab_size=300, special_tokens=["<unk>", "<eos>"],
                                                            initial_alphabet=tk.pre_tokenizers.ByteLevel.alphabet()))
    fast = tf.PreTrainedTokenizerFast(tokenizer_object=tok, unk_token="<unk>", eos_token="<eos>")
    fast.save_pretrained(d)
    cfg = {"model_type": "qwen2", "hidden_size": 64, "num_hidden_layers": 2, "intermediate_size": 128,
           "num_attention_heads": 4, "num_key_value_heads": 2, "rms_norm_eps": 1e-6,
           "vocab_size": tok.get_vocab_size(), "rope_theta": 10000.0, "tie_word_embeddings": True,
           "max_position_embeddings": 4096, "eos_token_id": tok.token_to_id("<eos>")}
    (d / "config.json").write_text(json.dumps(cfg))
    model = qwen2.Model(qwen2.ModelArgs.from_dict(cfg))
    mx.save_safetensors(str(d / "model.safetensors"), dict(tree_flatten(model.parameters())))
    return d, cfg


def test_mlx_backend_end_to_end(tiny_model_dir):
    from workloads.llm.backends import MLXBackend
    d, cfg = tiny_model_dir
    b = MLXBackend()
    info = b.load(str(d))
    assert info.weight_bytes > 0
    ids = b.tokenize("the quick brown fox jumps over the lazy dog " * 10)
    g = b.generate(ids[:32], 16)
    assert g.prompt_tokens == 32 and 1 <= g.generated_tokens <= 16
    assert len(g.token_times_s) == g.generated_tokens and g.token_times_s == sorted(g.token_times_s)
    assert g.ttft_s > 0 and "mlx_lm.stream_generate" in g.boundary
    ppl = b.perplexity(ids[:200], window=64)
    assert ppl is not None and 1 < ppl < 10 * cfg["vocab_size"]      # random model: ppl ~ vocab size
    g2 = b.generate(ids[:32], 16)
    assert g2.token_ids == g.token_ids                                 # greedy decoding is deterministic
    util = bench.bandwidth_utilization(info.weight_bytes, bench.kv_bytes_per_token(cfg, 40), g.decode_tps, 50.0)
    assert util is None or util["achieved_gbs"] > 0
