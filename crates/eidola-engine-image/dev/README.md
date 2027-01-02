# Fixture generator

Dev-only Python that produces the committed fixtures under `tests/fixtures/`. It is not a build input and `cargo test` never runs it.

`gen_fixtures.py` draws the test images itself, writes them in the one form of JPEG the crate accepts, and records what the references make of them: the pixels libjpeg-turbo decodes, through Pillow, and the patches that the Qwen and Muse image processors of Transformers return, at the commit pinned in its header. It also records torchvision's antialiased resize of generated noise over many shapes. Only hashes of the results are kept, since the crate must equal them exactly.

From the crate directory, with [`uv`](https://docs.astral.sh/uv/), which installs the Python and packages pinned in the script's header and in `gen_fixtures.py.lock`:

```sh
uv run --script dev/gen_fixtures.py
```

Regenerating on the same versions reproduces the committed files byte for byte. They were recorded on an arm64 Mac's CPU. Review a difference like code, and run `cargo test -p eidola-engine-image`.

Muse's filter needs torchvision 0.27 or later on a CPU: before that, and on a GPU, its processor falls back from Lanczos to bicubic.

After changing the script's dependencies, refresh the lock with `uv lock --script dev/gen_fixtures.py`.
