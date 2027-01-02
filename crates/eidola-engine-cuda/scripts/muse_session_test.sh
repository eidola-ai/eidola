#!/usr/bin/env bash
# The Muse session without a GPU: a dry run, and a session against stand-ins for cargo and
# nvidia-smi that is killed, resumed, refused on a capped card, and stopped by a kernel that
# differs. Run anywhere:
# `bash crates/eidola-engine-cuda/scripts/muse_session_test.sh`.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
T="$(mktemp -d "${TMPDIR:-/tmp}/muse-session.XXXXXXXX")"
trap 'rm -rf "$T"' EXIT
S="$HERE/muse_whole_session.sh"
fails=0
check() { # check <description> <condition...>
    local what="$1"; shift
    if "$@"; then echo "ok      $what"; else echo "FAILED  $what"; fails=$((fails + 1)); fi
}
fails_with() { # fails_with <text> <log> <command...>: it exits non-zero and says so
    local text="$1" log="$2"; shift 2
    if "$@" > "$log" 2>&1; then return 1; fi
    grep -q -- "$text" "$log"
}

mkdir -p "$T/kernels/cubin" "$T/bin" "$T/say"
cp "$HERE/../../eidola-engine-kernels/kernels.manifest.json" "$T/kernels/manifest.json"

# The steps name tests and phases that are there.
rc=0
DRY_RUN=1 WORK="$T/dry" KERNELS="$T/kernels" bash "$S" > "$T/log-dry" 2>&1 || rc=$?
check "a dry run exits zero" [ "$rc" -eq 0 ]
check "it marks nothing" [ -z "$(ls "$T/dry/out/done")" ]
for p in layers needle score blocks reproduce pace; do
    check "it would run the phase $p" grep -q -- "--example muse_whole -- $p --kernels $T/kernels" "$T/log-dry"
    check "$p is a phase" grep -q "^        \"$p\" => " "$HERE/../examples/muse_whole.rs"
done
for t in $(grep -o 'device_test_named muse_ops [a-z0-9_]*' "$S" | cut -d' ' -f3); do
    check "it would run $t on the device" grep -q -- "--test muse_ops -- --nocapture --test-threads 1 --exact $t" "$T/log-dry"
    check "$t is a test" grep -q "^fn $t()" "$HERE/../tests/muse_ops.rs"
done
for t in muse_tiny qwen_tiny qwen4_tiny; do check "$t is a suite" [ -e "$HERE/../tests/$t.rs" ]; done
check "it would run the bench" grep -q "would run: cargo run .* --example muse_kernel_bench -- $T/kernels" "$T/log-dry"

# The stand-ins. `cargo` prints what the tests and the bench print; files in $T/say change it.
echo 1000.00 > "$T/say/limit"
cat > "$T/bin/nvidia-smi" <<M
#!/bin/sh
case "\$*" in *power.limit*noheader*) cat "$T/say/limit" ;; *) echo "stand-in" ;; esac
M
cat > "$T/bin/cargo" <<M
#!/bin/bash
echo "\$*" >> "$T/calls"
case "\$*" in
    *muse_kernel_bench*)
        [ ! -e "$T/say/hang" ] || { touch "$T/hanging"; exec sleep 60; }
        echo '{"bench":"step","rows":2048,"ms":1}' ;;
    *kernels_equal_the_model_crate*)
        [ ! -e "$T/say/unequal" ] || { echo "test result: FAILED. 0 passed; 1 failed;"; exit 101; }
        echo "test result: ok. 1 passed; 0 failed;" ;;
    *) echo "test result: ok. 3 passed; 0 failed;" ;;
esac
M
chmod +x "$T/bin/"*
# The library puts ~/.cargo/bin first: an empty home keeps the stand-ins in front.
session() { # session <work> [steps...]
    local work="$1"; shift
    env HOME="$T/home" PATH="$T/bin:$PATH" WORK="$work" KERNELS="$T/kernels" \
        EIDOLA_MUSE_DIR=/model EIDOLA_MUSE_DRAFTER_DIR=/drafter EIDOLA_MUSE_STEPS=/steps bash "$S" "$@"
}
STEPS="muse_ops muse_tiny layers needle score blocks reproduce muse_bench regressions summary collect"

# Killed in the middle of the bench, then resumed.
touch "$T/say/hang"
session "$T/w" $STEPS > "$T/log-killed" 2>&1 &
pid=$!
for _ in $(seq 1 200); do [ -e "$T/hanging" ] && break; sleep 0.1; done
pkill -KILL -P "$pid" 2>/dev/null || true; kill -KILL "$pid" 2>/dev/null || true; wait "$pid" 2>/dev/null || true
rm "$T/say/hang"
check "a killed step is not marked" [ ! -e "$T/w/out/done/muse_bench" ]
check "the steps before it are" [ -e "$T/w/out/done/reproduce" ]
: > "$T/calls"
rc=0; session "$T/w" $STEPS > "$T/log-resumed" 2>&1 || rc=$?
check "it resumes and completes" [ "$rc" -eq 0 ]
check "it does not repeat a finished step" [ "$(grep -c muse_tiny "$T/calls")" -eq 0 ]
check "every step's result is collected" [ "$(grep -c '"status": 0' "$T/w/out/results.json")" -eq 9 ]

# A trace of a level that was cut short is no trace, whatever Nsight exits with.
cat > "$T/bin/nsys" <<M
#!/bin/bash
if [ "\$1" = export ]; then touch "$T/w/out/trace/decode64.sqlite.partial"; exit 0; fi
while [ "\$#" -gt 0 ]; do [ "\$1" != --out ] || echo "{\"complete\":\$(cat "$T/say/complete")}" > "\$2"; shift; done
M
chmod +x "$T/bin/nsys"
echo false > "$T/say/complete"
check "a trace of a level cut short fails" fails_with "decode64 was cut short" "$T/log-cut" env TRACES=decode64:0 bash -c "$(declare -f session); T='$T' S='$S'; session '$T/w' serve_trace"
check "and leaves none" [ ! -e "$T/w/out/trace/decode64.sqlite" ]
echo true > "$T/say/complete"
TRACES=decode64:0 session "$T/w" serve_trace > "$T/log-trace" 2>&1 || true
check "run again whole, it is kept" [ -e "$T/w/out/trace/decode64.sqlite" ]

# The verdict, and what may be timed.
check "a missing proof fails the verdict" fails_with "not passed: kernels" "$T/log-verdict" session "$T/w" verdict
touch "$T/w/out/done/kernels"
check "every proof passes it" session "$T/w" verdict
check "no serving is timed before the needle" fails_with "the needle was not found" "$T/log-serve" session "$T/serve" serve_d0
check "and no step" fails_with "the needle was not found" "$T/log-pace" session "$T/serve" pace

echo 600.00 > "$T/say/limit"
check "a capped card is refused" fails_with "the power limit is 600.00 W, under 950" "$T/log-capped" session "$T/capped" facts
check "and is not benched" fails_with "under 950" "$T/log-capped2" session "$T/capped" muse_bench

# A kernel test that fails fails the step, and the others still run.
echo 1000.00 > "$T/say/limit"; touch "$T/say/unequal"; : > "$T/calls"
check "a kernel that differs fails its step" fails_with "muse_ops exited with 1" "$T/log-unequal" session "$T/unequal" muse_ops
for t in every_bf16_value_quantises_to_the_references_code attention_cuts_agree; do
    check "$t still runs" grep -q "$t" "$T/calls"
done
rm "$T/say/unequal"
check "equal kernels pass it" session "$T/unequal" muse_ops

[ "$fails" -eq 0 ] && echo "all checks passed" || { echo "$fails checks FAILED"; exit 1; }
