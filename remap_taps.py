#!/usr/bin/env python3
"""Remap the tap layer indices of a Qwen4-35B-A3B DFlash2 drafter for Agnes-3.1-Flash.

Agnes 3.1 Flash is Qwen4-35B-A3B with layers 16-19 repeated twice more (48 = 40 + 8). A Qwen4-35B-A3B drafter reads
five target layers by index (`dflash.target_layers` = HF `target_layer_ids` + 1); on Agnes those indices land two copies
too early and the draft is blind. The remap points each tap at the layer it was trained on:

    Qwen4-35B-A3B taps (engine) 20, 24, 28, 32, 36   ->   Agnes 3.1 Flash  20, 32, 36, 40, 44
    (HF target_layer_ids        19, 23, 27, 31, 35)        (Agnes layers 19, 31, 35, 39, 43)

Only the KV array `dflash.target_layers` changes (same type, same length -> same header size); every tensor is copied
byte for byte. Standard library only, GGUF v3.

    python remap_taps.py <draft.gguf> [--out <out.gguf>] [--taps 20,32,36,40,44] [--dry-run]
"""
import argparse
import hashlib
import os
import struct
import sys

ITEM = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
FMT = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}


def rs(f):
    (n,) = struct.unpack("<Q", f.read(8))
    return f.read(n)


def ws(b):
    b = b.encode("utf-8") if isinstance(b, str) else bytes(b)
    return struct.pack("<Q", len(b)) + b


def read(path):
    kv, tensors = [], []
    with open(path, "rb") as f:
        assert f.read(4) == b"GGUF", "not a GGUF file"
        ver, n_t, n_kv = struct.unpack("<IQQ", f.read(20))
        assert ver == 3, "GGUF v3 expected"
        for _ in range(n_kv):
            key = rs(f).decode("utf-8")
            (ty,) = struct.unpack("<I", f.read(4))
            if ty == 8:
                b = rs(f)
                raw = struct.pack("<Q", len(b)) + b
            elif ty == 9:
                et, n = struct.unpack("<IQ", f.read(12))
                body = b"".join(ws(rs(f)) for _ in range(n)) if et == 8 else f.read(n * ITEM[et])
                raw = struct.pack("<IQ", et, n) + body
            else:
                raw = f.read(ITEM[ty])
            kv.append([key, ty, raw])
        for _ in range(n_t):
            name = rs(f).decode("utf-8")
            n_d = struct.unpack("<I", f.read(4))[0]
            dims = struct.unpack("<%dQ" % n_d, f.read(8 * n_d))
            ty, off = struct.unpack("<IQ", f.read(12))
            tensors.append([name, dims, ty, off])
        data_start = (f.tell() + 31) // 32 * 32
        f.seek(data_start)
        data = f.read()
    return kv, tensors, data_start, data


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("draft")
    ap.add_argument("--out")
    ap.add_argument("--taps", default="20,32,36,40,44", help="engine indices for Agnes 3.1 Flash (default)")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    taps = [int(x) for x in a.taps.split(",")]
    kv, tensors, ds, data = read(a.draft)
    hit = next(k for k in kv if k[0] == "dflash.target_layers")
    et, n = struct.unpack_from("<IQ", hit[2], 0)
    old = list(struct.unpack_from("<%d%s" % (n, FMT[et][1:]), hit[2], 12))
    print("dflash.target_layers: %s -> %s  (%d tensors untouched, %d bytes of tensor data)" % (old, taps, len(tensors), len(data)))
    if a.dry_run:
        return 0
    assert n == len(taps), "tap count differs (%d vs %d)" % (n, len(taps))
    hit[2] = struct.pack("<IQ", et, n) + struct.pack("<%d%s" % (n, FMT[et][1:]), *taps)
    out = a.out or a.draft
    tmp = out + ".tmp"
    blob = b"".join(ws(k) + struct.pack("<I", t) + raw for k, t, raw in kv)
    with open(tmp, "wb") as dst:
        dst.write(b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(kv)))
        dst.write(blob)
        for name, dims, ty, off in tensors:              # длина заголовка не изменилась: смещения те же
            nb = name.encode("utf-8")
            dst.write(struct.pack("<Q", len(nb)) + nb + struct.pack("<I", len(dims)) + struct.pack("<%dQ" % len(dims), *dims) + struct.pack("<IQ", ty, off))
        pos = dst.tell()
        dst.write(b"\x00" * (ds - pos))
        dst.write(data)
    os.replace(tmp, out)
    h = hashlib.sha256(open(out, "rb").read()).hexdigest()
    print("written %s  sha256 %s  (tensors byte-identical to the source; only dflash.target_layers differs)" % (out, h[:16]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
