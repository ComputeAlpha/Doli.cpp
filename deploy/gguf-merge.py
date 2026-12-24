#!/usr/bin/env python3
"""Merge a split GGUF (NAME-00001-of-0000N.gguf ...) into one file.

    deploy/gguf-merge.py FIRST_SHARD OUT.gguf

Doli reads single files only (qwen4_spec 3.1). This does what llama.cpp's
`llama-gguf-split --merge` does, with the standard library alone, so a
fresh install needs no llama.cpp build: the first shard's metadata without
`split.no` and `split.count` set to 0 (as llama.cpp writes them, so the
result is byte-identical to its merge), every shard's tensors in order with their offsets
recomputed, and the data copied tensor by tensor at the file's alignment.
"""

import os
import re
import struct
import sys

GGUF_MAGIC = b"GGUF"
# Value types (gguf.md): sizes of the fixed-width ones.
FIXED = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
STRING, ARRAY = 8, 9
ALIGN_KEY = "general.alignment"


class Reader:
    def __init__(self, f):
        self.f = f

    def take(self, n):
        b = self.f.read(n)
        if len(b) != n:
            raise ValueError("truncated GGUF header")
        return b

    def u32(self):
        return struct.unpack("<I", self.take(4))[0]

    def u64(self):
        return struct.unpack("<Q", self.take(8))[0]

    def string(self):
        n = self.u64()
        return self.take(n)

    def value(self, t):
        """The raw bytes of a value of type t (for copying), and its Python value for scalars/strings."""
        if t in FIXED:
            raw = self.take(FIXED[t])
            fmt = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}[t]
            return raw, struct.unpack(fmt, raw)[0]
        if t == STRING:
            s = self.string()
            return struct.pack("<Q", len(s)) + s, s.decode("utf-8", "replace")
        if t == ARRAY:
            et = self.u32()
            n = self.u64()
            parts = [struct.pack("<IQ", et, n)]
            for _ in range(n):
                parts.append(self.value(et)[0])
            return b"".join(parts), None
        raise ValueError(f"unknown GGUF value type {t}")


def read_header(path):
    """(version, [(key, type, raw value bytes, value)], [(name, dims, type, offset)], data start, alignment)."""
    with open(path, "rb") as f:
        r = Reader(f)
        if r.take(4) != GGUF_MAGIC:
            raise ValueError(f"{path}: not a GGUF file")
        version = r.u32()
        if version < 2:
            raise ValueError(f"{path}: GGUF version {version} is not supported")
        n_tensors, n_kv = r.u64(), r.u64()
        kvs = []
        for _ in range(n_kv):
            key = r.string().decode("utf-8")
            t = r.u32()
            raw, val = r.value(t)
            kvs.append((key, t, raw, val))
        tensors = []
        for _ in range(n_tensors):
            name = r.string()
            nd = r.u32()
            dims = [r.u64() for _ in range(nd)]
            ttype = r.u32()
            off = r.u64()
            tensors.append((name, dims, ttype, off))
        align = next((v for k, _, _, v in kvs if k == ALIGN_KEY), 32)
        pos = f.tell()
        data_start = (pos + align - 1) // align * align
    return version, kvs, tensors, data_start, align


def shard_paths(first):
    m = re.match(r"^(.*)-00001-of-(\d{5})\.gguf$", first)
    if not m:
        raise SystemExit(f"{first}: expected a first shard named NAME-00001-of-0000N.gguf")
    n = int(m.group(2))
    paths = [f"{m.group(1)}-{i:05d}-of-{m.group(2)}.gguf" for i in range(1, n + 1)]
    for p in paths:
        if not os.path.exists(p):
            raise SystemExit(f"missing shard {p}")
    return paths


def main():
    if len(sys.argv) != 3:
        raise SystemExit(__doc__.strip().splitlines()[2].strip())
    first, out = sys.argv[1], sys.argv[2]
    shards = [(p, *read_header(p)) for p in shard_paths(first)]
    version, kvs, _, _, align = shards[0][1:]
    # As llama.cpp's merge: the first shard's keys, split.no and split.count zeroed in place.
    def zeroed(kv):
        key, t, raw, val = kv
        return (key, t, b"\0" * len(raw), 0) if key in ("split.no", "split.count") else kv

    kvs = [zeroed(kv) for kv in kvs]

    # Every tensor, its shard and where its data starts and ends there.
    entries = []
    for path, _, _, tensors, data_start, _ in shards:
        size = os.path.getsize(path)
        offs = [t[3] for t in tensors] + [size - data_start]
        for i, (name, dims, ttype, off) in enumerate(tensors):
            # A tensor's bytes run to the next tensor's offset (or the file end), padding included.
            entries.append((path, data_start, name, dims, ttype, off, offs[i + 1] - off))

    def padded(n):
        return (n + align - 1) // align * align

    header = [GGUF_MAGIC, struct.pack("<IQQ", version, len(entries), len(kvs))]
    for key, t, raw, _ in kvs:
        k = key.encode("utf-8")
        header += [struct.pack("<Q", len(k)), k, struct.pack("<I", t), raw]
    new_off = 0
    for _, _, name, dims, ttype, _, span in entries:
        header += [struct.pack("<Q", len(name)), name, struct.pack("<I", len(dims))]
        header += [struct.pack("<Q", d) for d in dims]
        header += [struct.pack("<IQ", ttype, new_off)]
        new_off += padded(span)
    head = b"".join(header)

    tmp = out + ".part"
    with open(tmp, "wb") as o:
        o.write(head)
        o.write(b"\0" * (padded(len(head)) - len(head)))
        total = len(entries)
        for i, (path, data_start, name, _, _, off, span) in enumerate(entries):
            with open(path, "rb") as f:
                f.seek(data_start + off)
                left = span
                while left:
                    b = f.read(min(left, 64 << 20))
                    if not b:
                        raise SystemExit(f"{path}: truncated tensor data ({name.decode()})")
                    o.write(b)
                    left -= len(b)
            o.write(b"\0" * (padded(span) - span))
            if (i + 1) % 100 == 0 or i + 1 == total:
                print(f"\r{i + 1}/{total} tensors", end="", flush=True)
    print()
    os.replace(tmp, out)
    print(f"{out}: {len(entries)} tensors from {len(shards)} shards, {os.path.getsize(out)} bytes")


if __name__ == "__main__":
    main()
