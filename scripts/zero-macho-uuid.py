#!/usr/bin/env python3
"""Zero LC_UUID in every slice of a Mach-O binary, in place.

    zero-macho-uuid.py BINARY

The linker computes LC_UUID from a hash that includes nondeterministic
linker state, so it differs between builds whose compiled code is identical.
flake.nix zeroes it in each binary it ships, before the ad-hoc signing pass.
BINARY is a thin 64-bit or a universal Mach-O; one without an LC_UUID is
refused. Stdlib only.
"""

import struct
import sys

MH_MAGIC_64 = 0xFEEDFACF
FAT_MAGIC = 0xCAFEBABE
LC_UUID = 0x1B


def zero_uuid(data, offset):
    magic = struct.unpack_from("<I", data, offset)[0]
    if magic != MH_MAGIC_64:
        sys.exit(f"error: bad Mach-O magic {magic:#x} at offset {offset:#x}")
    ncmds = struct.unpack_from("<I", data, offset + 16)[0]
    pos = offset + 32
    for _ in range(ncmds):
        cmd, cmdsize = struct.unpack_from("<II", data, pos)
        if cmd == LC_UUID:
            data[pos + 8 : pos + 24] = b"\x00" * 16
            return
        pos += cmdsize
    sys.exit(f"error: LC_UUID not found at offset {offset:#x}")


def main():
    if len(sys.argv) != 2:
        sys.exit("usage: zero-macho-uuid.py BINARY")
    with open(sys.argv[1], "r+b") as binary:
        data = bytearray(binary.read())
        if struct.unpack_from(">I", data, 0)[0] == FAT_MAGIC:
            for i in range(struct.unpack_from(">I", data, 4)[0]):
                zero_uuid(data, struct.unpack_from(">I", data, 8 + i * 20 + 8)[0])
        else:
            zero_uuid(data, 0)
        binary.seek(0)
        binary.write(data)


if __name__ == "__main__":
    main()
