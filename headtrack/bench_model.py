"""카메라 없이 모델 추론 시간만 잰다. CPU와 NPU(QNN 델리게이트)를 같은 입력으로 비교.

    python3 bench_model.py --model face_landmark_detector.tflite
    python3 bench_model.py --model ... --runs 500 --threads 4

출력: 모델 입출력 모양, 백엔드별 평균/중앙값/95% 추론 시간, 두 출력의 차이.
"""
from __future__ import annotations

import argparse
import time

import numpy as np


def make(model: str, delegate: str | None, threads: int):
    from ai_edge_litert.interpreter import Interpreter, load_delegate
    if delegate:
        it = Interpreter(model_path=model,
                         experimental_delegates=[load_delegate(delegate, {"backend_type": "htp"})])
    else:
        it = Interpreter(model_path=model, num_threads=threads)
    it.allocate_tensors()
    return it


def random_input(detail, rng):
    shape, dtype = detail["shape"], detail["dtype"]
    if np.issubdtype(dtype, np.integer):
        info = np.iinfo(dtype)
        return rng.integers(info.min, info.max, size=shape, endpoint=True).astype(dtype)
    return rng.random(shape, dtype=np.float32).astype(dtype)


def bench(it, x, runs: int, warmup: int):
    inp = it.get_input_details()[0]
    for _ in range(warmup):
        it.set_tensor(inp["index"], x)
        it.invoke()
    times = []
    for _ in range(runs):
        it.set_tensor(inp["index"], x)
        t0 = time.perf_counter()
        it.invoke()
        times.append((time.perf_counter() - t0) * 1000)
    outs = [it.get_tensor(o["index"]).astype(np.float32) for o in it.get_output_details()]
    return np.array(times), outs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--delegate", default="libQnnTFLiteDelegate.so")
    ap.add_argument("--runs", type=int, default=300)
    ap.add_argument("--warmup", type=int, default=30)
    ap.add_argument("--threads", type=int, default=4, help="CPU 기준선 스레드 수")
    args = ap.parse_args()

    rng = np.random.default_rng(0)
    cpu = make(args.model, None, args.threads)
    inp = cpu.get_input_details()[0]
    print(f"입력 : {inp['shape']} {inp['dtype'].__name__}  양자화 {inp['quantization']}")
    for o in cpu.get_output_details():
        print(f"출력 : {o['name']:40s} {o['shape']}  (원소 {int(np.prod(o['shape']))}개)")
    x = random_input(inp, rng)

    results = {}
    t, out_cpu = bench(cpu, x, args.runs, args.warmup)
    results[f"CPU {args.threads}스레드"] = t
    try:
        npu = make(args.model, args.delegate, args.threads)
        t, out_npu = bench(npu, x, args.runs, args.warmup)
        results["NPU (QNN HTP)"] = t
    except Exception as e:  # 델리게이트를 못 찾거나 로드 실패
        out_npu = None
        print(f"\nNPU 델리게이트 로드 실패: {type(e).__name__}: {e}")

    print()
    for name, t in results.items():
        print(f"{name:14s} 평균 {t.mean():7.3f} ms   중앙값 {np.median(t):7.3f}   95% {np.percentile(t, 95):7.3f}   "
              f"→ 최대 {1000 / np.median(t):6.0f} 추론/초")
    if out_npu is not None:
        diff = max(float(np.abs(a - b).max()) for a, b in zip(out_cpu, out_npu))
        print(f"\nCPU와 NPU 출력의 최대 차이: {diff:.4g}  (양자화 모델이면 작은 차이는 정상)")
        speedup = np.median(results[f'CPU {args.threads}스레드']) / np.median(results['NPU (QNN HTP)'])
        print(f"NPU 속도 향상: {speedup:.1f}배" + ("   ← 1배 근처면 NPU에서 안 돌고 있을 수 있음" if speedup < 1.5 else ""))


if __name__ == "__main__":
    main()
