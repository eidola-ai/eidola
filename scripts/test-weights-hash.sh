#!/usr/bin/env bash
# Holds scripts/weights-hash.py (the standalone recompute of a model's weights
# hash, docs/model-identity.md) to the hash the gateway's own code computes:
# the gateway's catalog fixture lists a real weights directory beside it, and
# its tests (`the_fixtures_weights_directory_hashes_to_its_row`) hold that
# directory to the fixture's sha256. Here the script must reach the same hash,
# verify the directory against the fixture, and refuse each way it can be
# wrong. Python 3.11+ standard library only, no toolchain.
set -euo pipefail

cd "$(dirname "$0")/.."
script=scripts/weights-hash.py
fixture=crates/eidola-server-gateway/tests/fixtures/models/fixture-family/flash.toml
weights=crates/eidola-server-gateway/tests/fixtures/models/fixture-family/weights

expected=$(python3 -I -c 'import sys, tomllib; print(tomllib.load(open(sys.argv[1], "rb"))["sha256"])' "$fixture")
[ ${#expected} -eq 64 ] || { echo "no sha256 in $fixture" >&2; exit 1; }

echo "── the script's hash is the fixture's ──"
actual=$(python3 -I "$script" hash "$weights")
[ "$actual" = "$expected" ] || { echo "hash $actual, fixture says $expected" >&2; exit 1; }
echo "  $actual"

echo "── the sha256sum procedure agrees ──"
if command -v sha256sum >/dev/null; then sum=(sha256sum); else sum=(shasum -a 256); fi
piped=$(cd "$weights" && LC_ALL=C ls *.safetensors config.json model.safetensors.index.json \
    tokenizer.json chat_template.jinja generation_config.json 2>/dev/null \
  | LC_ALL=C sort | xargs "${sum[@]}" | "${sum[@]}" | cut -d' ' -f1)
[ "$piped" = "$expected" ] || { echo "sha256sum procedure gives $piped" >&2; exit 1; }
echo "  ok"

echo "── verify accepts the fixture's directory ──"
python3 -I "$script" verify "$fixture" "$weights" >/dev/null
echo "  ok"

tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
refused() {
  if python3 -I "$script" verify "$fixture" "$tmp/w" >"$tmp/out" 2>&1; then
    echo "verify accepted $1" >&2; exit 1
  fi
  grep -q "$2" "$tmp/out" || { echo "verify refused $1, but not with \"$2\":" >&2; cat "$tmp/out" >&2; exit 1; }
  echo "  refused: $1"
}
fresh() { rm -rf "$tmp/w"; cp -R "$weights" "$tmp/w"; }

echo "── verify refuses each way a directory can be wrong ──"
fresh; printf 'x' > "$tmp/w/model-00003-of-00002.safetensors"
refused "an extra shard the engine would hash" "the engine would hash it"
fresh; printf 'shard 1ne' > "$tmp/w/model-00001-of-00002.safetensors"
refused "a file with other bytes of the same size" "sha256"
fresh; printf 'shard one!' > "$tmp/w/model-00001-of-00002.safetensors"
refused "a file of another size" "bytes, the catalog says"
fresh; rm "$tmp/w/tokenizer.json"
refused "a missing file" "tokenizer.json: missing"
fresh; python3 -I -c 'import sys; t = open(sys.argv[1]).read(); open(sys.argv[2], "w").write(t.replace(sys.argv[3], "0" * 64))' "$fixture" "$tmp/bad.toml" "$expected"
if python3 -I "$script" verify "$tmp/bad.toml" "$weights" >"$tmp/out" 2>&1; then
  echo "verify accepted a catalog whose sha256 is not its manifest's" >&2; exit 1
fi
grep -q "the manifest of the listed files hashes to" "$tmp/out"
echo "  refused: a catalog whose sha256 is not its manifest's aggregate"

echo "weights-hash script: agrees with the gateway's hash, and refuses what it should."

# Qwen3.5 has no generation_config.json; DeepSeek can also omit the template.
# Retry a partial download over a fake HTTP reader, preserving verified files.
python3 -I - "$script" "$tmp" <<'PY'
import importlib.util, io, json, pathlib, sys
spec = importlib.util.spec_from_file_location("weights_hash", sys.argv[1])
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
root = pathlib.Path(sys.argv[2])
files = {"config.json": b"{}", "tokenizer.json": b"{}", "model.safetensors": b"weights"}
rows = [{"path": name, "size": len(data), "sha256": module.hashlib.sha256(data).hexdigest()} for name, data in files.items()]
sha = module.aggregate([(f["path"], f["sha256"]) for f in rows])
catalog = root / "qwen.json"
catalog.write_text(json.dumps({"sha256": sha, "weights": {"repo": "Qwen/test", "revision": "a" * 40, "files": rows}}))
target = root / "download"
target.mkdir()
(target / "config.json").write_bytes(files["config.json"])
(target / "model.safetensors.part").write_bytes(b"interrupted")
requested = []
def fetch(url, **kwargs):
    assert "/resolve/" + "a" * 40 + "/" in url
    name = url.rsplit("/", 1)[1]
    requested.append(name)
    return io.BytesIO(files[name])
module.urllib.request.urlopen = fetch
assert module.download(str(catalog), str(target))
assert "config.json" not in requested
assert not (target / "model.safetensors.part").exists()
assert module.directory_hash(str(target)) == sha
requested.clear()
assert module.download(str(catalog), str(target))
assert not requested
(target / "model.safetensors").write_bytes(b"changed")
try:
    module.download(str(catalog), str(target))
except SystemExit as e:
    assert "existing file differs" in str(e)
else:
    raise AssertionError("overwrote existing changed weights")
print("optional artifacts and interrupted downloads: ok")
PY

# A tiktoken directory (Qwen4's): no tokenizer.json; tokenizer_config.json is
# covered beside tiktoken.model, and only there.
python3 -I - "$script" "$tmp" <<'PY'
import importlib.util, pathlib, sys
spec = importlib.util.spec_from_file_location("weights_hash", sys.argv[1])
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
root = pathlib.Path(sys.argv[2]) / "tiktoken"
root.mkdir()
files = {
    "config.json": b"{}",
    "generation_config.json": b"{}",
    "tiktoken.model": b"ranks",
    "tokenizer_config.json": b"{}",
    "model.safetensors": b"weights",
    "README.md": b"not covered",
}
for name, data in files.items():
    (root / name).write_bytes(data)
covered = [n for n in files if n != "README.md"]
want = module.aggregate([(n, module.hashlib.sha256(files[n]).hexdigest()) for n in covered])
assert module.directory_hash(str(root)) == want
(root / "tiktoken.model").unlink()
(root / "tokenizer.json").write_bytes(b"{}")
plain = [n for n in covered if n not in ("tiktoken.model", "tokenizer_config.json")] + ["tokenizer.json"]
data = dict(files, **{"tokenizer.json": b"{}"})
want = module.aggregate([(n, module.hashlib.sha256(data[n]).hexdigest()) for n in plain])
assert module.directory_hash(str(root)) == want
print("a tiktoken vocabulary and its special tokens: ok")
PY

# A drafter has no tokenizer. The node's tests
# (`a_drafters_hash_is_the_scripts`) hold the same directory to the same hash.
drafter=crates/eidola-engine-model/tests/fixtures/muse_tiny_d128/drafter
expected=0750e4271c049122f98f8f89876acd16c47445b4ea31ef17e3cf84d83dfb49e2
actual=$(python3 -I "$script" hash "$drafter")
[ "$actual" = "$expected" ] || { echo "the drafter's hash is $actual, not $expected" >&2; exit 1; }
piped=$(cd "$drafter" && "${sum[@]}" config.json model.safetensors | "${sum[@]}" | cut -d' ' -f1)
[ "$piped" = "$expected" ] || { echo "sha256sum procedure gives $piped for the drafter" >&2; exit 1; }
refused_hash() {
  if python3 -I "$script" hash "$tmp/w" >"$tmp/out" 2>&1; then
    echo "hash accepted $1" >&2; exit 1
  fi
  grep -q "$2" "$tmp/out" || { echo "hash refused $1, but not with \"$2\":" >&2; cat "$tmp/out" >&2; exit 1; }
}
fresh; rm "$tmp/w/tokenizer.json"
refused_hash "a model without its tokenizer" "no tokenizer"
for config in '{"architectures": ["MuseGlimmerForConditionalGeneration"]}' '{"architectures": "DFlash2DraftModel"}' '[]' 'not JSON'; do
  printf '%s' "$config" > "$tmp/w/config.json"
  refused_hash "a directory without a tokenizer whose config.json is $config" "no tokenizer"
done
rm -rf "$tmp/w"; cp -R "$drafter" "$tmp/w"; rm "$tmp/w/model.safetensors"
refused_hash "a drafter without its weights" "no \*.safetensors shard"
echo "a drafter, and no other model without a tokenizer: ok"
