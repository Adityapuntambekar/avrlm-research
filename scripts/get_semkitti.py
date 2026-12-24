"""A7 step 3a: fetch only every 10th velodyne scan of SemanticKITTI sequences 00-10 (never the full 80 GB zip).

  python scripts/get_semkitti.py index    # checks HTTP range support, reads the remote zip index, prints the size
  python scripts/get_semkitti.py scans    # fetches the scans (resumable; every file is CRC-checked)
  python scripts/get_semkitti.py labels   # labels zip (179 MB), keeps only the labels of those scans
Data goes to data/semantickitti (git-ignored). KITTI and SemanticKITTI: CC BY-NC-SA; cite both.
"""
import io
import json
import os
import shutil
import struct
import sys
import time
import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor

import requests

SCANS = "https://s3.eu-central-1.amazonaws.com/avg-kitti/data_odometry_velodyne.zip"
LABELS = "http://www.semantic-kitti.org/assets/data_odometry_labels.zip"
ROOT, INDEX = "data/semantickitti", "data/semantickitti/index.json"
STEP, MIN_FREE_GB, MAX_TOTAL_GB = 10, 10, 6


def get_range(s, url, start, end):
    """Bytes start..end-1. Never accepts a full-file answer."""
    for k in range(6):
        try:
            with s.get(url, headers={"Range": f"bytes={start}-{end - 1}"}, stream=True, timeout=60) as r:
                if r.status_code != 206:
                    raise SystemExit(f"range request answered {r.status_code}, not 206; stop")
                b = r.content
            if len(b) == end - start:
                return b
        except requests.RequestException as e:
            print("retry:", type(e).__name__, flush=True)
        time.sleep(min(60, 5 * 2 ** k))
    raise RuntimeError("no connection after 6 tries")


class Remote(io.RawIOBase):
    """Seekable view of a remote file, read in 1 MB blocks; enough for zipfile to parse the index."""
    B = 1 << 20

    def __init__(self, s, url, size):
        self.s, self.url, self.size, self.pos, self.cache = s, url, size, 0, {}

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=0):
        self.pos = off + (0, self.pos, self.size)[whence]
        return self.pos

    def read(self, n=-1):
        end = self.size if n is None or n < 0 else min(self.size, self.pos + n)
        out = b""
        while self.pos < end:
            b = self.pos // self.B
            if b not in self.cache:
                self.cache[b] = get_range(self.s, self.url, b * self.B, min(self.size, (b + 1) * self.B))
            part = self.cache[b][self.pos - b * self.B:end - b * self.B]
            out += part
            self.pos += len(part)
        return out


def wanted(name):
    p = name.split("/")
    return len(p) >= 4 and p[-2] == "velodyne" and p[-1].endswith(".bin") and p[-3].isdigit() \
        and int(p[-3]) <= 10 and int(p[-1][:-4]) % STEP == 0


def index():
    s = requests.Session()
    h = s.head(SCANS, timeout=60)
    size = int(h.headers["Content-Length"])
    print(f"server: {h.status_code}, {size / 1e9:.1f} GB, Accept-Ranges: {h.headers.get('Accept-Ranges')}")
    get_range(s, SCANS, 0, 16)
    print("range request works (206)")
    items = [dict(name=i.filename, off=i.header_offset, csize=i.compress_size, size=i.file_size, crc=i.CRC, method=i.compress_type)
             for i in zipfile.ZipFile(Remote(s, SCANS, size)).infolist() if wanted(i.filename)]
    per = {}
    for i in items:
        q = i["name"].split("/")[-3]
        per[q] = per.get(q, 0) + 1
    os.makedirs(ROOT, exist_ok=True)
    json.dump(items, open(INDEX, "w"))
    print(f"{len(items)} scans, download {sum(i['csize'] for i in items) / 1e9:.2f} GB, on disk {sum(i['size'] for i in items) / 1e9:.2f} GB")
    print("per sequence", per)


def out_path(name, kind):
    seq, f = name.split("/")[-3], name.split("/")[-1]
    return os.path.join(ROOT, "dataset", "sequences", seq, kind, f)


def write(path, data):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path + ".part", "wb") as f:
        f.write(data)
    os.replace(path + ".part", path)


def fetch(s, i):
    path = out_path(i["name"], "velodyne")
    if os.path.exists(path) and os.path.getsize(path) == i["size"]:
        return 0
    if shutil.disk_usage(".").free < MIN_FREE_GB * 1e9:
        raise SystemExit("less than 10 GB free; stop")
    b = get_range(s, SCANS, i["off"], i["off"] + 30 + len(i["name"]) + 64 + i["csize"])
    if b[:4] != b"PK\x03\x04":
        raise SystemExit("unexpected zip layout; stop")
    a, e = struct.unpack("<HH", b[26:30])
    raw = b[30 + a + e:30 + a + e + i["csize"]]
    if len(raw) < i["csize"]:
        raise SystemExit("zip entry longer than expected; stop")
    data = zlib.decompress(raw, -15) if i["method"] == 8 else raw
    if len(data) != i["size"] or zlib.crc32(data) != i["crc"]:
        raise RuntimeError(f"checksum mismatch: {i['name']}")
    write(path, data)
    return i["csize"]


def scans():
    items = json.load(open(INDEX))
    if sum(i["size"] for i in items) > MAX_TOTAL_GB * 1e9:
        raise SystemExit("more than expected; stop")
    s, t0, got = requests.Session(), time.time(), 0
    with ThreadPoolExecutor(4) as ex:
        for k, n in enumerate(ex.map(lambda i: fetch(s, i), items), 1):
            got += n
            if k % 100 == 0 or k == len(items):
                print(f"{time.strftime('%H:%M:%S')} {k}/{len(items)} scans, {got / 1e9:.2f} GB, {got / 1e6 / (time.time() - t0):.1f} MB/s", flush=True)
    print("SCANS DONE", flush=True)


def labels():
    z = os.path.join(ROOT, "data_odometry_labels.zip")
    if not os.path.exists(z):
        with requests.get(LABELS, stream=True, timeout=60) as r:
            r.raise_for_status()
            n = int(r.headers["Content-Length"])
            if n > 400e6:
                raise SystemExit(f"labels zip is {n / 1e6:.0f} MB, expected about 179; stop")
            with open(z + ".part", "wb") as f:
                for c in r.iter_content(1 << 20):
                    f.write(c)
        if os.path.getsize(z + ".part") != n:
            raise SystemExit("labels download incomplete; run again")
        os.replace(z + ".part", z)
    zf, names = zipfile.ZipFile(z), None
    names = {(n.split("/")[-3], n.split("/")[-1][:-6]): n for n in zf.namelist() if n.endswith(".label")}
    miss = bad = 0
    for i in json.load(open(INDEX)):
        q = i["name"].split("/")
        n = names.get((q[-3], q[-1][:-4]))
        if n is None:
            miss += 1
            continue
        data = zf.read(n)                                   # zipfile checks the CRC
        bad += len(data) // 4 != i["size"] // 16            # one label per point
        write(out_path(n, "labels"), data)
    print(f"LABELS DONE, missing {miss}, wrong length {bad}", flush=True)


if __name__ == "__main__":
    {"index": index, "scans": scans, "labels": labels}[sys.argv[1]]()
