# CompilerBench V3.
#   make all          data -> new run -> stages 2a, 3, 4a -> report (laptop)
#   make apple        stage 6 (Core ML) on the Mac; `make apple-energy` adds powermetrics (sudo)
#   make aihub        stage 5 on Snapdragon via Qualcomm AI Hub (needs a token)
#   make analysis     quantization analysis suite on the current run
#   make smoke        whole local pipeline on random weights/images in an isolated smoke run (~3 min)
#   make test         unit + integration + failure tests (no hardware)
#   make kernels      build + test the C++ kernels; `make kernels-bench` runs the benchmark
#   make dashboard    ingest the current run and serve the analytics dashboard on :8765
PY ?= python3
RUN = CB_RUN_ID=$$(cat runs/$(if $(CB_SMOKE),smoke,production)/CURRENT)

.PHONY: all data run-init export quant executorch report apple apple-energy aihub analysis probe passes \
        smoke smoke-clean test test-all hardware-test failure-matrix kernels kernels-bench dashboard ingest clean \
        m3 adaround qat cle bandwidth-peak llm llm-energy frontend final-eval

all: data run-init export quant executorch report

# Everything that needs the M3 (and AI Hub), resumable, in one command. See docs/RUNBOOK.md.
m3:          ; ./scripts/run_m3.sh

data:        ; $(PY) data_prep.py --n-calib 1024 --n-qat-per-class 200 --holdout imagenetv2
run-init:    ; $(PY) -m orchestration.cli init
export:      ; $(PY) stage2a_onnx.py
quant:       ; $(PY) stage3_quantize.py
executorch:  ; $(PY) stage4a_executorch.py
report:      ; $(PY) report.py
apple:       ; $(PY) stage6_apple.py
apple-energy:; sudo -E $(PY) stage6_apple.py --energy-s 30
aihub:       ; $(PY) stage5_aihub.py && $(PY) report.py
probe:       ; $(PY) -m validation.xnnpack_probe
passes:      ; $(PY) -m benchmarks.compiler_pass_bench

analysis:
	$(PY) -m quantization.analysis weights
	$(PY) -m quantization.analysis groups
	$(PY) -m quantization.analysis sensitivity
	$(PY) -m quantization.analysis mixed
	$(PY) -m quantization.analysis entropy-check
	$(PY) -m quantization.analysis bias-correction
	$(PY) -m quantization.analysis cle

adaround:    ; $(PY) -m quantization.adaround --iters 1000 --n-images 64
qat:         ; $(PY) -m quantization.qat --steps 1500 --batch 32 --device $${QAT_DEVICE:-cpu}
cle:         ; $(PY) -m quantization.analysis cle
final-eval:
	CB_FINAL_EVAL=1 $(PY) stage2a_onnx.py
	CB_FINAL_EVAL=1 $(PY) stage3_quantize.py --configs static_per_channel_minmax static_per_tensor_minmax --split holdout --no-profile
	CB_FINAL_EVAL=1 $(PY) stage4a_executorch.py --variants xnnpack_fp32 xnnpack_int8 --split holdout

bandwidth-peak: kernels
	mkdir -p build && ./kernels/build/cb_bandwidth_peak --mib 2048 --theoretical-gbs 102.4 > build/bandwidth_peak.json
	cat build/bandwidth_peak.json
llm:         ; $(PY) -m workloads.llm.bench
llm-energy:  ; sudo -E $(PY) -m workloads.llm.bench --prompt-lens 128 --reps 1 --energy
frontend:    ; cd analytics/dashboard-react && npm ci && npm test && npm run build

# Isolated smoke run: separate data cache (data/cache/smoke), separate run dir (runs/smoke), never touches README.
smoke:
	CB_SMOKE=1 $(PY) -m orchestration.cli init
	CB_SMOKE=1 $(PY) stage2a_onnx.py --iters 30 --sessions 1
	CB_SMOKE=1 $(PY) stage3_quantize.py --n-calib 32 --iters 20 --rounds 2
	CB_SMOKE=1 $(PY) stage4a_executorch.py --n-calib 32 --iters 20 --rounds 2 --portable-eval-limit 4
	CB_SMOKE=1 $(PY) stage6_apple.py --convert-only --variants coreml_fp32_cpu || true
	CB_SMOKE=1 $(PY) report.py --allow-incomplete

smoke-clean: ; rm -rf runs/smoke data/cache/smoke

test:
	CB_NO_APP=1 $(PY) -m pytest tests -m "not hardware" --junitxml=build/junit.xml -o junit_family=xunit2

test-all: test
	cd kernels && cmake -S . -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j && ./build/cb_kernel_test

hardware-test: ; CB_HARDWARE=1 $(PY) -m pytest tests/hardware -m hardware

failure-matrix: test ; $(PY) tools/failure_matrix.py build/junit.xml

kernels:
	cmake -S kernels -B kernels/build -DCMAKE_BUILD_TYPE=Release && cmake --build kernels/build -j
	./kernels/build/cb_kernel_test
	tools/inspect_asm.sh kernels/build
kernels-bench: kernels ; ./kernels/build/cb_kernel_bench > $$(mkdir -p build && echo build/kernel_bench.json) && cat build/kernel_bench.json

ingest:    ; $(PY) -m analytics.ingest
dashboard: ingest ; $(PY) -m uvicorn analytics.api.app:app --port 8765

clean: ; rm -rf build kernels/build runs/smoke data/cache/smoke
