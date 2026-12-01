#!/usr/bin/env bash
# Everything that has to run on the MacBook Air M3, in order, resumable.
#
#   ./scripts/run_m3.sh                 # all steps (asks for your sudo password once, for powermetrics)
#   ENERGY=0 ./scripts/run_m3.sh        # skip the power/energy steps (no sudo)
#   SKIP="qat aihub" ./scripts/run_m3.sh
#   ONLY="llm" ./scripts/run_m3.sh
#   FORCE=1 ./scripts/run_m3.sh         # ignore checkpoints and redo every step
#
# Each completed step writes build/m3/done/<step>; rerunning skips finished steps, so an
# interruption (lid closed, network drop) costs only the step in progress. Logs: build/m3/logs/.
# Plug in to AC power, quit other apps, and expect roughly 3-5 hours (QAT and the 30-minute
# sustained runs are the long ones). Results end up in runs/, results/v3/, docs/M3_RESULTS.md
# and docs/RESUME_LINES.md.
set -euo pipefail
cd "$(dirname "$0")/.."
ROOT=$(pwd)
B="$ROOT/build/m3"; mkdir -p "$B/done" "$B/logs"

[[ "$(uname -s)" == "Darwin" && "$(uname -m)" == "arm64" ]] || { echo "run this on the Apple Silicon Mac"; exit 1; }
PY=${PY:-python3.11}
command -v "$PY" >/dev/null || PY=python3

want() {   # want <step>: true unless excluded by ONLY / SKIP / an existing checkpoint
  local s=$1
  [[ -n "${ONLY:-}" && " $ONLY " != *" $s "* ]] && return 1
  [[ " ${SKIP:-} " == *" $s "* ]] && return 1
  [[ "${FORCE:-0}" != 1 && -f "$B/done/$s" ]] && { echo "== $s: done earlier, skipping"; return 1; }
  return 0
}
step() {   # step <name> <command...>: run, log, checkpoint
  local s=$1; shift
  want "$s" || return 0
  echo "== $s  ($(date '+%H:%M'))"
  if ( "$@" ) > "$B/logs/$s.log" 2>&1; then
    date > "$B/done/$s"; tail -3 "$B/logs/$s.log" | sed 's/^/   /'
  else
    echo "!! $s failed; see build/m3/logs/$s.log (rerun the script to retry from here)"; tail -20 "$B/logs/$s.log"; exit 1
  fi
}

if [[ "${ENERGY:-1}" == 1 ]]; then
  echo "powermetrics needs root for the energy steps: enter your password once (or run with ENERGY=0)."
  sudo -v
  ( while true; do sudo -n true; sleep 50; kill -0 "$$" 2>/dev/null || exit; done ) 2>/dev/null &
  # files written by the root energy steps must stay usable by you: repair now and on exit
  fix_owner() { sudo -n chown -R "$(id -u):$(id -g)" runs build data configs 2>/dev/null || true; }
  fix_owner
  trap fix_owner EXIT
fi

# ------------------------------------------------------------------ environment
setup() {
  [[ -d .venv ]] || "$PY" -m venv .venv
  source .venv/bin/activate
  pip install -q --upgrade pip
  pip install -q -r requirements-dev.txt -r requirements-analytics.txt -r requirements-apple.txt
}
step setup setup
source .venv/bin/activate
PY=python

# ------------------------------------------------------------------ correctness first
step tests          make test
step kernels        make kernels
step hw_tests       env CB_HARDWARE=1 $PY -m pytest tests/hardware/test_apple_silicon.py -m hardware -k "not powermetrics"

# ------------------------------------------------------------------ data (Imagenette + ImageNetV2 holdout + QAT split)
step data           $PY data_prep.py --n-calib 1024 --n-qat-per-class 200 --holdout imagenetv2

# ------------------------------------------------------------------ core pipeline on the dev split
step run_init       $PY -m orchestration.cli init
step stage2a        $PY stage2a_onnx.py
step stage3         $PY stage3_quantize.py
step stage4a        $PY stage4a_executorch.py
step stage6         $PY stage6_apple.py
step deployment     $PY -m experiments.deployment

# ------------------------------------------------------------------ mechanisms and quantization methods
RUN_DIR="runs/production/$(cat runs/production/CURRENT 2>/dev/null || echo not-initialized)"
step dyn_breakdown  $PY -m experiments.dynamic_int8_breakdown --out "$RUN_DIR/profiles/dynamic_breakdown.json"
step q_weights      $PY -m quantization.analysis weights
step q_groups       $PY -m quantization.analysis groups
step q_sensitivity  $PY -m quantization.analysis sensitivity
step q_mixed        $PY -m quantization.analysis mixed
step q_entropy      $PY -m quantization.analysis entropy-check
step q_sweep        $PY -m quantization.analysis calib-sweep
step q_biascorr     $PY -m quantization.analysis bias-correction
step q_cle          $PY -m quantization.analysis cle
step adaround       $PY -m quantization.adaround --iters 1000 --n-images 64
step qat            $PY -m quantization.qat --steps 1500 --batch 32 --device cpu
step qat_control    $PY -m quantization.qat --fp32-control --steps 1500 --batch 32 --device mps
step qat_compare    $PY -m quantization.qat --compare-only
step passes         $PY -m benchmarks.compiler_pass_bench --out "$RUN_DIR/profiles/compiler_passes.json"

# ------------------------------------------------------------------ kernels and bandwidth (the resume's bandwidth claim)
step bandwidth      bash -c "./kernels/build/cb_bandwidth_peak --mib 2048 --reps 10 --theoretical-gbs 102.4 > build/bandwidth_peak.json && cat build/bandwidth_peak.json | head -30"
step kernels_bench  bash -c "./kernels/build/cb_kernel_bench > build/kernel_bench.json && tools/inspect_asm.sh kernels/build > build/kernel_asm.txt"

# ------------------------------------------------------------------ on-device LLM (the resume's LLM claim)
llm_setup() {
  if command -v ollama >/dev/null; then
    (pgrep -x ollama >/dev/null || (ollama serve >/dev/null 2>&1 &) ); sleep 3
    ollama pull qwen2.5:0.5b
  else
    echo "ollama not installed: the Ollama model will be reported unavailable"
  fi
}
step llm_setup      llm_setup
step llm            $PY -m workloads.llm.bench --prompt-lens 128 1024 --gen-tokens 128 --reps 5

# ------------------------------------------------------------------ power, energy, sustained thermal (root)
if [[ "${ENERGY:-1}" == 1 ]]; then
  step energy_coreml  sudo -E env "PATH=$PATH" $PY stage6_apple.py --energy-s 30
  step llm_cond_user  $PY -m experiments.llm_conditions --tag user
  step llm_cond_root  sudo -E env "PATH=$PATH" $PY -m experiments.llm_conditions --tag root
  step energy_llm     sudo -E env "PATH=$PATH" $PY -m workloads.llm.bench --prompt-lens 128 --reps 1 --energy
  step sustained_ane  sudo -E env "PATH=$PATH" $PY -m experiments.sustained_power --variant coreml_fp16_ane --minutes 1 10 30 --notes "run_m3.sh, AC power"
  step sustained_ort  sudo -E env "PATH=$PATH" $PY -m experiments.sustained_power --variant ort_static_per_channel_minmax --minutes 1 10 --notes "run_m3.sh, AC power"
  step hw_power_test  sudo -E env "PATH=$PATH" CB_HARDWARE=1 $PY -m pytest tests/hardware/test_apple_silicon.py -m hardware -k powermetrics
fi

# ------------------------------------------------------------------ Snapdragon via AI Hub (uses your AI Hub quota)
if [[ -f "$HOME/.qai_hub/client.ini" ]]; then
  step aihub_check  env CB_HARDWARE=1 $PY -m pytest tests/hardware/test_snapdragon.py -m hardware
  step aihub        $PY stage5_aihub.py --n-eval 500
else
  echo "== aihub: no ~/.qai_hub/client.ini; run 'qai-hub configure --api_token <TOKEN>' and rerun to include stage 5"
fi

# ------------------------------------------------------------------ final evaluation on the locked splits (once)
final() {
  export CB_FINAL_EVAL=1
  $PY stage2a_onnx.py                                              # adds test + holdout references
  for s in holdout test; do
    $PY stage3_quantize.py --configs static_per_channel_minmax static_per_tensor_minmax --split "$s" --no-profile --rounds 2
    $PY stage4a_executorch.py --variants xnnpack_fp32 xnnpack_int8 --split "$s" --rounds 2 \
        --probe "$RUN_DIR/profiles/xnnpack_probe.json"
    $PY stage6_apple.py --variants coreml_fp16_ane coreml_w8_all --split "$s" --iters 100 --sessions 1
  done
}
step final_eval     final
step aa_calib       $PY tools/aa_calibrate.py --repeats 2

# ------------------------------------------------------------------ publish and collect evidence
step report         $PY report.py
step ingest         bash -c "$PY -m analytics.ingest && for d in runs/llm/*/; do [[ -f \$d/results.json ]] && $PY -m analytics.ingest --llm-run \$d; done"
step failure_matrix make failure-matrix
step evidence       $PY tools/collect_evidence.py

echo
echo "Done. Read docs/M3_RESULTS.md and docs/RESUME_LINES.md, then commit:"
echo "  git add -A && git commit -m 'V3 results on M3' && git push"
echo "Dashboard: make dashboard  (http://localhost:8765)"
