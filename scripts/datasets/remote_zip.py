#!/usr/bin/env python3
"""List and selectively extract members of a remote ZIP over HTTP range requests.

Written for the STONE dataset, which ships as a single 322.5 GB Google Drive zip.
Downloading all of it to reach the traversability ground truth would cost ~646 GB
of peak disk and many hours. A zip keeps its central directory at the END of the
file, so with `Accept-Ranges: bytes` we can read the index first, see what is
inside, and then fetch only the members we actually need.

    list     read the central directory and print the contents
    extract  fetch only the members matching a pattern

Handles ZIP64, which any archive over 4 GB requires.

This is read-only and polite: it issues a handful of ranged GETs for the index,
then one ranged GET per extracted member.
"""
from __future__ import annotations

import argparse
import fnmatch
import io
import os
import re
import struct
import sys
import time
import zlib
from typing import List, Optional, Tuple

import requests

EOCD_SIG = b"PK\x05\x06"
EOCD64_LOC_SIG = b"PK\x06\x07"
EOCD64_SIG = b"PK\x06\x06"
CEN_SIG = b"PK\x01\x02"


class QuotaExceeded(RuntimeError):
    """The host refused the range because the file is over its download quota.

    Google Drive signals this with HTTP 200 and an HTML page, not an error status,
    so it reads as a successful empty read unless the content type is checked.
    """


def _quota_reason(body: bytes) -> str:
    """Pull the human sentence out of an HTML refusal page."""
    t = body.decode("utf-8", "replace")
    m = re.search(r"<title>(.*?)</title>", t, re.S)
    title = re.sub(r"\s+", " ", m.group(1)).strip() if m else "HTML page, not data"
    m = re.search(r"(Sorry,[^<]{0,300}?\.)", t)
    msg = re.sub(r"&#39;", "'", m.group(1)).strip() if m else ""
    return f"{title}. {msg}".strip()


class RemoteFile:
    """A seekable, read-only view of a URL that supports byte ranges."""

    def __init__(self, url: str, session: Optional[requests.Session] = None,
                 params: Optional[dict] = None):
        self.url = url
        self.params = params or {}
        self.s = session or requests.Session()
        h = self.s.get(url, params=self.params, stream=True, timeout=60,
                       headers={"Range": "bytes=0-0"})
        if h.status_code != 206:
            if "text/html" in h.headers.get("Content-Type", ""):
                raise QuotaExceeded(_quota_reason(h.content))
            raise RuntimeError(
                f"the server does not support range requests (HTTP {h.status_code}); "
                "selective extraction is impossible, the whole archive must be fetched")
        cr = h.headers.get("Content-Range", "")
        h.close()
        m = re.search(r"/(\d+)$", cr)
        if not m:
            raise RuntimeError(f"cannot read the total size from Content-Range: {cr!r}")
        self.size = int(m.group(1))

    # Read in slices, 1 MiB at a time. This size is measured, not guessed: on
    # 2026-10-01, under an active quota block, Drive served 4 KiB, 256 KiB and
    # 512 KiB ranges but refused 64 KiB and 1 MiB in the same minute, so refusal is
    # random rather than size-based. Per-request latency is ~1.1 s whatever the
    # size, so throughput rises with the chunk: 256 KiB gave 0.24 MB/s and 512 KiB
    # gave 0.46 MB/s. 1 MiB was refused often enough to be a bad bet.
    CHUNK = 512 << 10

    # Per-attempt ceiling. Keep it low: a hung socket costs ATTEMPTS*TIMEOUT per
    # chunk, and an earlier 180 s version spent 25 minutes producing nothing.
    TIMEOUT = 45
    ATTEMPTS = 12

    def read(self, offset: int, length: int, progress: str = "") -> bytes:
        """Fetch [offset, offset+length). `progress` labels the stderr ticker."""
        if length <= 0:
            return b""
        length = min(length, self.size - offset)
        out = bytearray()
        t0 = time.time()
        while len(out) < length:
            lo = offset + len(out)
            hi = min(lo + self.CHUNK, offset + length) - 1
            want = hi - lo + 1
            got = b""
            quota = ""
            for attempt in range(self.ATTEMPTS):
                try:
                    h = self.s.get(self.url, params=self.params, stream=True,
                                   timeout=self.TIMEOUT,
                                   headers={"Range": f"bytes={lo}-{hi}"})
                    ctype = h.headers.get("Content-Type", "")
                    got = h.content if h.status_code in (200, 206) else b""
                    h.close()
                    # A quota refusal arrives as "HTTP 200" plus an HTML page, so
                    # the status line alone cannot be trusted. It is also NOT
                    # permanent: measured on 2026-10-01, a 64 KiB range drew the
                    # quota page in the same minute a 512 KiB range was served. So
                    # this is a retryable event, and the whole read succeeds by
                    # being patient rather than by asking for less.
                    if "text/html" in ctype:
                        quota = _quota_reason(got)
                        got = b""
                    elif len(got) == want:
                        break
                    else:
                        got = b""                 # short: a throttle
                except requests.RequestException:
                    got = b""
                # Back off: Drive throttles by request rate, so retrying at once
                # just earns another refusal.
                time.sleep(min(2.0 * (attempt + 1), 15.0))
            if not got:
                if quota:
                    raise QuotaExceeded(
                        f"bytes {lo}-{hi} refused on all {self.ATTEMPTS} attempts. "
                        f"The host says: {quota} This is a limit on the FILE, shared "
                        "by everyone downloading it, so waiting is the only remedy; "
                        "a different account or IP does not help.")
                raise RuntimeError(
                    f"bytes {lo}-{hi} came back short on all {self.ATTEMPTS} "
                    "attempts, without a quota page.")
            out += got
            if progress and (len(out) % (8 << 20) < self.CHUNK or len(out) == length):
                el = time.time() - t0
                print(f"  {progress}: {len(out)/1e6:7.1f} / {length/1e6:.1f} MB "
                      f"({len(out)/1e6/max(el, 1e-9):.2f} MB/s)",
                      file=sys.stderr, flush=True)
        return bytes(out)


class Member:
    __slots__ = ("name", "compress_type", "comp_size", "uncomp_size", "header_offset")

    def __init__(self, name, ct, cs, us, off):
        self.name, self.compress_type = name, ct
        self.comp_size, self.uncomp_size, self.header_offset = cs, us, off

    def __repr__(self):
        return f"<{self.name} {self.uncomp_size/1e6:.1f}MB>"


def _find_eocd(rf: RemoteFile) -> Tuple[int, int, int]:
    """Return (central_dir_offset, central_dir_size, entry_count), ZIP64-aware."""
    tail_len = min(rf.size, 128 * 1024)
    tail = rf.read(rf.size - tail_len, tail_len)
    i = tail.rfind(EOCD_SIG)
    if i < 0:
        raise RuntimeError("no end-of-central-directory record: not a zip?")
    count, cd_size, cd_off = struct.unpack("<HII", tail[i + 10:i + 20])

    j = tail.rfind(EOCD64_LOC_SIG)
    if j >= 0 and (cd_off == 0xFFFFFFFF or cd_size == 0xFFFFFFFF or count == 0xFFFF):
        (eocd64_off,) = struct.unpack("<Q", tail[j + 8:j + 16])
        blk = rf.read(eocd64_off, 56)
        if blk[:4] != EOCD64_SIG:
            raise RuntimeError("ZIP64 end-of-central-directory signature not found")
        count = struct.unpack("<Q", blk[32:40])[0]
        cd_size = struct.unpack("<Q", blk[40:48])[0]
        cd_off = struct.unpack("<Q", blk[48:56])[0]
    return cd_off, cd_size, count


def read_index(rf: RemoteFile) -> List[Member]:
    cd_off, cd_size, count = _find_eocd(rf)
    print(f"central directory: {count} entries, {cd_size/1e6:.1f} MB "
          f"at offset {cd_off}", file=sys.stderr)
    cd = rf.read(cd_off, cd_size, progress="central directory")
    out, p = [], 0
    while p + 46 <= len(cd) and cd[p:p + 4] == CEN_SIG:
        (ct,) = struct.unpack("<H", cd[p + 10:p + 12])
        cs, us = struct.unpack("<II", cd[p + 20:p + 28])
        nlen, elen, clen = struct.unpack("<HHH", cd[p + 28:p + 34])
        (lho,) = struct.unpack("<I", cd[p + 42:p + 46])
        name = cd[p + 46:p + 46 + nlen].decode("utf-8", "replace")
        extra = cd[p + 46 + nlen:p + 46 + nlen + elen]

        # ZIP64 extra field carries the real values when the 32-bit ones saturate.
        if 0xFFFFFFFF in (cs, us, lho):
            q = 0
            while q + 4 <= len(extra):
                hid, hsz = struct.unpack("<HH", extra[q:q + 4])
                if hid == 0x0001:
                    v, r = [], extra[q + 4:q + 4 + hsz]
                    for orig in (us, cs, lho):
                        if orig == 0xFFFFFFFF and len(r) >= 8:
                            v.append(struct.unpack("<Q", r[:8])[0]); r = r[8:]
                        else:
                            v.append(orig)
                    us, cs, lho = v
                    break
                q += 4 + hsz
        out.append(Member(name, ct, cs, us, lho))
        p += 46 + nlen + elen + clen
    return out


def extract(rf: RemoteFile, m: Member, dest: str) -> int:
    """Fetch and inflate one member. Returns bytes written."""
    head = rf.read(m.header_offset, 30)
    if head[:4] != b"PK\x03\x04":
        raise RuntimeError(f"{m.name}: local header signature missing")
    nlen, elen = struct.unpack("<HH", head[26:30])
    data = rf.read(m.header_offset + 30 + nlen + elen, m.comp_size)
    if m.compress_type == 0:
        raw = data
    elif m.compress_type == 8:
        raw = zlib.decompress(data, -zlib.MAX_WBITS)
    else:
        raise NotImplementedError(f"{m.name}: compression method {m.compress_type}")
    os.makedirs(os.path.dirname(dest) or ".", exist_ok=True)
    with open(dest, "wb") as fh:
        fh.write(raw)
    return len(raw)


def drive_url(file_id: str) -> Tuple[str, dict, requests.Session]:
    """Resolve a Google Drive id past the virus-scan interstitial."""
    s = requests.Session()
    r = s.get(f"https://drive.google.com/uc?id={file_id}&export=download", timeout=45)
    tok = re.search(r'name="confirm" value="([^"]+)"', r.text)
    uid = re.search(r'name="uuid" value="([^"]+)"', r.text)
    p = {"id": file_id, "export": "download", "confirm": tok.group(1) if tok else "t"}
    if uid:
        p["uuid"] = uid.group(1)
    return "https://drive.usercontent.google.com/download", p, s


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["list", "extract"])
    ap.add_argument("--url", help="direct URL to the zip")
    ap.add_argument("--drive-id", help="Google Drive file id")
    ap.add_argument("--pattern", default="*", help="glob over member names")
    ap.add_argument("--out-dir", default=".")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--max-bytes", type=float, default=None,
                    help="stop once this many uncompressed bytes are written")
    a = ap.parse_args()

    if a.drive_id:
        url, params, sess = drive_url(a.drive_id)
        rf = RemoteFile(url, sess, params)
    elif a.url:
        rf = RemoteFile(a.url)
    else:
        print("give --url or --drive-id", file=sys.stderr)
        return 2
    print(f"archive: {rf.size/1e9:.1f} GB", file=sys.stderr)

    members = read_index(rf)
    sel = [m for m in members if fnmatch.fnmatch(m.name, a.pattern)]
    print(f"{len(sel)} of {len(members)} members match {a.pattern!r}, "
          f"{sum(m.uncomp_size for m in sel)/1e9:.2f} GB uncompressed")

    if a.action == "list":
        for m in sel[:a.limit or 200]:
            print(f"  {m.uncomp_size/1e6:10.2f} MB  {m.name}")
        return 0

    written = 0
    for i, m in enumerate(sel[:a.limit] if a.limit else sel):
        if m.name.endswith("/"):
            continue
        if a.max_bytes and written >= a.max_bytes:
            print(f"stopping at --max-bytes ({written/1e9:.2f} GB)")
            break
        dest = os.path.join(a.out_dir, m.name)
        written += extract(rf, m, dest)
        print(f"  [{i+1}] {m.name}  ({m.uncomp_size/1e6:.1f} MB)")
    print(f"wrote {written/1e9:.2f} GB into {a.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
