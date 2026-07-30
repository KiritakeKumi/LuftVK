#!/usr/bin/env python3
import struct
import sys


def main() -> int:
    if len(sys.argv) != 4:
        sys.stderr.write("usage: embed_spv.py <in.spv> <out.h> <symbol>\n")
        return 2

    in_path, out_path, symbol = sys.argv[1], sys.argv[2], sys.argv[3]

    with open(in_path, "rb") as f:
        blob = f.read()

    if len(blob) % 4 != 0:
        sys.stderr.write(f"{in_path}: length {len(blob)} is not a multiple of 4\n")
        return 1

    words = struct.unpack(f"<{len(blob) // 4}I", blob)

    if not words or words[0] != 0x07230203:
        got = f"0x{words[0]:08x}" if words else "<empty>"
        sys.stderr.write(f"{in_path}: bad SPIR-V magic {got}\n")
        return 1

    lines = [
        "#pragma once",
        "#include <stddef.h>",
        "#include <stdint.h>",
        "",
        f"static const uint32_t {symbol}[] = {{",
    ]

    for i in range(0, len(words), 8):
        chunk = ", ".join(f"0x{word:08x}u" for word in words[i:i + 8])
        lines.append(f"    {chunk},")

    lines += [
        "};",
        f"static const size_t {symbol}_size = sizeof({symbol});",
        "",
    ]

    with open(out_path, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines))

    return 0


if __name__ == "__main__":
    sys.exit(main())
