#!/usr/bin/env bash
# The first Qwen4 session on one B200, no checkpoint: Qwen4's kernels and CUTLASS
# instances proven on the device, the tiny model's exact profile against the CPU
# reference executor, the device suites of the architectures already served
# (unchanged), and the kernels Qwen4 shares with Qwen3.8 timed at Qwen4's shapes.
#
#   qwen4_probe_session.sh [step ...]     (no argument: every step, in order)
#   DRY_RUN=1 qwen4_probe_session.sh      print every command, run none
#
#   steps: facts setup build kernels_build kernels qwen4_kernels qwen4_cutlass
#          cutlass_params qwen4_tiny qwen_regressions regressions qwen4_bench
#          summary collect
#
# - `kernels_build` builds the kernel set on this x86_64 machine (Docker, the
#   pinned Nix) and requires the committed manifest byte for byte;
# - `qwen4_kernels`: the three Qwen4 kernel families (ops, experts, index) against
#   the model crate bit for bit (`tests/qwen4_ops.rs`);
# - `qwen4_cutlass`: the BF16-out GEMM against the rounded f32 GEMM, each split part
#   against the unsplit GEMM over its range, and each routed row of the grouped FP8
#   GEMM against the dense swapped GEMM of that row alone (`tests/qwen4_cutlass.rs`);
# - `cutlass_params`: the Rust-built CUTLASS Params against CUTLASS's host path,
#   descriptors encoded by this machine's driver (`tests/mimo_cutlass_params.rs`;
#   a skip fails the step);
# - `qwen4_tiny`: the executor's exact profile on the device against the CPU
#   reference executor step for step (`tests/qwen4_tiny.rs`);
# - `qwen_regressions`: Qwen3.8's device suites (kernels, the tiny scenarios, the
#   fast profile's reproducibility), unchanged; Qwen3.5 runs on these kernels too;
# - `regressions`: MiMo's and DeepSeek's device suites that need no checkpoint,
#   unchanged;
# - `qwen4_bench`: copy bandwidth, the DeltaNet recurrence at Qwen4's heads
#   (decode, drafted and prefill rows), FA2 at head dimension 256 at Qwen4's heads
#   (1 to 256 rows, 1,024 to 8,192 keys), the cipher and the host copies over the
#   DeltaNet part of a state image, and a chain of 600 small dependent launches
#   queued directly and from a graph (`examples/qwen4_kernel_bench.rs`), as JSON
#   lines in $OUT/qwen4_bench.jsonl;
# - `collect` (never marked): every test's result from the step logs and the bench
#   lines, in $OUT/results.json and $OUT/results.txt, and $OUT packed into
#   $WORK/qwen4-probe-out.tgz.
#
# Expected on a fresh 20-vCPU box (estimates): setup and build 25 to 35 minutes,
# kernels_build 15 to 30 (first toolkit download), kernels and each Qwen4 step a
# few minutes, qwen_regressions 10 to 25, regressions 5 to 10, qwen4_bench 5 to 10.
# WORK defaults to ~/eidola-qwen4; see qwen_session_lib.sh for markers, resumption,
# DRY_RUN and the environment.
WORK="${WORK:-$HOME/eidola-qwen4}"
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/qwen_session_lib.sh"
UNMARKED="$UNMARKED collect "

qwen4_kernels() { device_tests qwen4_ops; }
qwen4_cutlass() { device_tests qwen4_cutlass; }
cutlass_params() {
    if [ -n "$DRY_RUN" ]; then
        device_tests mimo_cutlass_params
        return 0
    fi
    device_tests mimo_cutlass_params 2>&1 | tee "$OUT/cutlass_params.txt"
    if grep -qi 'skipping' "$OUT/cutlass_params.txt"; then
        die "the Params were not checked against this machine's driver"
    fi
}
qwen4_tiny() { device_tests qwen4_tiny; }
qwen_regressions() { device_tests qwen_ops qwen_tiny qwen_fast; }
regressions() {
    device_tests smoke sampler kv_cipher mimo_gemm mimo_moe_gemm mimo_attention mimo_kv \
        mimo_copy_rows mimo_qkv_rope_kv mimo_quant_ops mimo_moe_ops mimo_preconditions \
        deepseek_ops deepseek_gemm_ref deepseek_attention deepseek_index deepseek_tiny
}

qwen4_bench() {
    if [ -n "$DRY_RUN" ]; then
        (cd "$REPO" && x cargo run --release --locked -p eidola-engine-cuda --example qwen4_kernel_bench -- "$KERNELS")
        return 0
    fi
    (cd "$REPO" && cargo run --release --locked -p eidola-engine-cuda --example qwen4_kernel_bench -- \
        "$KERNELS") | tee "$OUT/qwen4_bench.txt"
    grep '^{' "$OUT/qwen4_bench.txt" > "$OUT/qwen4_bench.jsonl" || die "the bench printed no measurement"
}

# Each test's result from the logs of the steps that ran: `ignored` as libtest
# printed it, `FAILED` for a test in its binary's failure list, `ok` for any other
# test of a binary that finished, and `unfinished` for a test of a binary that
# never reported (a crash).
collect() {
    if [ -n "$DRY_RUN" ]; then
        say "would write $OUT/results.json and $OUT/results.txt and pack $OUT into $WORK/qwen4-probe-out.tgz"
        return 0
    fi
    command -v python3 >/dev/null || { sudo apt-get install -y python3 || die "no python3"; }
    python3 -I - "$OUT" <<'EOF'
import json, os, re, sys

out = sys.argv[1]
steps = {}
if os.path.exists(f"{out}/steps.txt"):
    for line in open(f"{out}/steps.txt"):
        name, status, seconds = line.split()
        steps[name] = {"status": int(status), "seconds": int(seconds)}
tests = []
running = re.compile(r"^\s*Running (?:tests|unittests)/(\S+?)\.rs")
# Test output can share libtest's start line; only a whole-line status is final.
started = re.compile(r"^test (\S+) \.\.\. ?(.*)$")
summary = re.compile(r"^test result: (ok|FAILED)\.")
for step in sorted(steps):
    path = f"{out}/logs/{step}.log"
    if not os.path.exists(path):
        continue
    binary, current, failing = None, {}, False
    def close():
        for name, result in current.items():
            result = "unfinished" if result == "pending" else result
            tests.append({"step": step, "binary": binary, "test": name, "result": result})
    for line in open(path, errors="replace"):
        line = line.rstrip("\n")
        if m := running.match(line):
            close()
            binary, current, failing = m.group(1), {}, False
        elif m := started.match(line):
            result = m.group(2)
            if result.startswith("ignored, "):
                result = "ignored"
            current[m.group(1)] = result if result in ("ok", "FAILED", "ignored") else "pending"
        elif line == "failures:":
            failing = True
        elif failing and line.startswith("    ") and line.strip() in current:
            current[line.strip()] = "FAILED"
        elif summary.match(line):
            failing = False
            for name, result in current.items():
                if result == "pending":
                    current[name] = "ok"
    close()
bench = []
if os.path.exists(f"{out}/qwen4_bench.jsonl"):
    bench = [json.loads(l) for l in open(f"{out}/qwen4_bench.jsonl") if l.strip()]
json.dump({"steps": steps, "tests": tests, "bench": bench}, open(f"{out}/results.json", "w"), indent=1)
with open(f"{out}/results.txt", "w") as f:
    for name, s in steps.items():
        f.write(f"step {name}: {'pass' if s['status'] == 0 else 'FAIL'} ({s['seconds']} s)\n")
    counts = {}
    for t in tests:
        counts[t["result"]] = counts.get(t["result"], 0) + 1
    f.write(f"tests: {counts}\n")
    for t in tests:
        if t["result"] not in ("ok", "ignored"):
            f.write(f"  {t['result']}: {t['binary']} {t['test']} ({t['step']})\n")
    for b in bench:
        f.write(json.dumps(b) + "\n")
print(open(f"{out}/results.txt").read())
EOF
    # run_step's tee is still writing this log while the archive is made.
    tar czf "$WORK/qwen4-probe-out.tgz" --exclude="$(basename "$OUT")/logs/collect.log" \
        -C "$(dirname "$OUT")" "$(basename "$OUT")"
    say "packed $WORK/qwen4-probe-out.tgz ($(du -h "$WORK/qwen4-probe-out.tgz" | cut -f1))"
}

main "facts setup build kernels_build kernels qwen4_kernels qwen4_cutlass cutlass_params qwen4_tiny qwen_regressions regressions qwen4_bench summary collect" "" "$@"
