#!/usr/bin/env python3
"""Take the static CLI out of an exported image: OCI_TAR DIGEST OUT ARCH.

OCI_TAR is a `type=oci` export of the image. Nothing is taken from it unless
its one manifest is DIGEST, and every blob on the path from there to the binary
is hashed against the name it is addressed by, so the bytes written are the
file that image carries. The image is `FROM scratch` with the binary as
`/eidola`, which must appear exactly once across its layers and be a static
64-bit little-endian ELF executable for ARCH.
"""

import gzip
import hashlib
import io
import json
import struct
import sys
import tarfile

layout_path, want, out_path, arch = sys.argv[1:5]

MANIFEST_TYPE = "application/vnd.oci.image.manifest.v1+json"
LAYER_TYPE = "application/vnd.oci.image.layer.v1.tar+gzip"
BINARY = "eidola"
# ELF e_machine for each architecture a static CLI is built for.
MACHINES = {"amd64": 62, "arm64": 183}
PT_DYNAMIC, PT_INTERP, DT_NULL, DT_NEEDED = 2, 3, 0, 1


def die(message):
    print("error: {}".format(message), file=sys.stderr)
    sys.exit(1)


with tarfile.open(layout_path, "r:") as layout:
    def blob(digest):
        if not digest.startswith("sha256:"):
            die("unsupported digest {!r}".format(digest))
        member = layout.extractfile("blobs/sha256/" + digest[len("sha256:"):])
        if member is None:
            die("the export has no blob {}".format(digest))
        data = member.read()
        got = "sha256:" + hashlib.sha256(data).hexdigest()
        if got != digest:
            die("blob {} hashes to {}".format(digest, got))
        return data

    index = json.loads(layout.extractfile("index.json").read())
    manifests = index.get("manifests", [])
    if len(manifests) != 1:
        die("the export holds {} manifests; the cli image is one".format(len(manifests)))
    descriptor = manifests[0]
    if descriptor.get("mediaType") != MANIFEST_TYPE:
        die("the export is a {}, not an image manifest".format(descriptor.get("mediaType")))
    if descriptor.get("digest") != want:
        die(
            "the exported image is {}, but the build recorded {} — the binary "
            "would not be the one the manifest row covers".format(
                descriptor.get("digest"), want
            )
        )
    manifest = json.loads(blob(want))

    found = []
    for layer in manifest.get("layers", []):
        if layer.get("mediaType") != LAYER_TYPE:
            die("unsupported layer type {!r}".format(layer.get("mediaType")))
        with tarfile.open(fileobj=io.BytesIO(gzip.decompress(blob(layer["digest"]))), mode="r:") as fs:
            for entry in fs:
                name = entry.name
                while name.startswith("./"):
                    name = name[2:]
                name = name.lstrip("/")
                if name == BINARY or name == ".wh." + BINARY:
                    if not entry.isreg():
                        die("/{} in layer {} is not a regular file".format(BINARY, layer["digest"]))
                    found.append(fs.extractfile(entry).read())

if len(found) != 1:
    die("the image carries /{} {} times; expected exactly once".format(BINARY, len(found)))
elf = found[0]


def check_static(elf):
    if elf[:4] != b"\x7fELF":
        die("/{} is not an ELF file".format(BINARY))
    if elf[4] != 2 or elf[5] != 1:
        die("/{} is not a 64-bit little-endian ELF".format(BINARY))
    e_type, e_machine = struct.unpack_from("<HH", elf, 16)
    if e_machine != MACHINES[arch]:
        die("/{} is for ELF machine {}, not {} ({})".format(BINARY, e_machine, arch, MACHINES[arch]))
    if e_type not in (2, 3):
        die("/{} is not an executable (ELF type {})".format(BINARY, e_type))
    e_phoff, = struct.unpack_from("<Q", elf, 32)
    e_phentsize, e_phnum = struct.unpack_from("<HH", elf, 54)
    for i in range(e_phnum):
        p_type, _, p_offset, _, _, p_filesz = struct.unpack_from("<IIQQQQ", elf, e_phoff + i * e_phentsize)
        if p_type == PT_INTERP:
            die("/{} names a program interpreter; it is not static".format(BINARY))
        if p_type == PT_DYNAMIC:
            for at in range(p_offset, p_offset + p_filesz, 16):
                d_tag, _ = struct.unpack_from("<qQ", elf, at)
                if d_tag == DT_NULL:
                    break
                if d_tag == DT_NEEDED:
                    die("/{} needs a shared library; it is not static".format(BINARY))


if arch not in MACHINES:
    die("no static CLI is built for {!r}".format(arch))
check_static(elf)
with open(out_path, "wb") as handle:
    handle.write(elf)
