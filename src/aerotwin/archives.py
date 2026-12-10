"""Read selected members from the public Figshare ZIP64 archives."""

import io
import re
import shutil
import time
import zlib
from concurrent.futures import ThreadPoolExecutor
from hashlib import file_digest
from pathlib import Path
from urllib.error import URLError
from urllib.request import Request, urlopen
from zipfile import ZipFile

# Figshare collection 4488089 v1, file IDs and published byte sizes.
ARCHIVES = {
    "Undamaged": (15129185, 53609050314),
    "D04": (15117569, 26804589215),
    "D12": (15122537, 26804610548),
    "D16": (15130364, 26804608838),
    "D24": (15130196, 26804598535),
}


class RangeFile(io.RawIOBase):
    def __init__(self, file_id: int, size: int):
        self.url = f"https://ndownloader.figshare.com/files/{file_id}"
        self.size = size
        self.position = 0
        self.buffer = b""
        self.start = 0

    def seek(self, offset, whence=io.SEEK_SET):
        self.position = (0, self.position, self.size)[whence] + offset
        if self.position < 0:
            raise ValueError("Negative archive offset")
        return self.position

    def tell(self):
        return self.position

    def seekable(self):
        return True

    def readable(self):
        return True

    def read(self, length=-1):
        remaining = max(0, self.size - self.position)
        length = remaining if length < 0 else min(length, remaining)
        if not length:
            return b""
        stop = self.position + length
        if not (self.start <= self.position and stop <= self.start + len(self.buffer)):
            end = min(self.size, self.position + max(length, 4 * 1024 * 1024)) - 1
            header = f"bytes={self.position}-{end}"
            request = Request(self.url, headers={"Range": header})
            for attempt in range(4):
                try:
                    with urlopen(request, timeout=90) as response:
                        expected = f"bytes {self.position}-{end}/{self.size}"
                        if response.status != 206 or response.headers.get("Content-Range") != expected:
                            raise OSError(f"Figshare did not honor {header}")
                        data = response.read(end - self.position + 1)
                        if len(data) != end - self.position + 1:
                            raise OSError("Truncated archive response")
                    break
                except (OSError, URLError):
                    if attempt == 3:
                        raise
                    time.sleep(2**attempt)
            self.buffer, self.start = data, self.position
        result = self.buffer[self.position - self.start:stop - self.start]
        self.position = stop
        return result


def open_archive(label):
    return ZipFile(RangeFile(*ARCHIVES[label]))


def extract_member(archive, name, output: Path):
    """Write atomically after ZIP CRC verification by ZipExtFile."""
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(".part")
    try:
        with archive.open(name) as source, temporary.open("wb") as target:
            shutil.copyfileobj(source, target)
        temporary.replace(output)
    finally:
        temporary.unlink(missing_ok=True)


def verify_crc(path: Path, expected: int):
    checksum = 0
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            checksum = zlib.crc32(block, checksum)
    return checksum == expected


def download(root: Path, per_arm: int = 6, frequency: int = 40, workers: int = 6):
    """Sample each warming and cooling arm at evenly spaced measurement indices."""
    import json

    if per_arm < 1 or frequency not in range(40, 261, 20) or workers < 1:
        raise ValueError("Use a positive sample/worker count and a published frequency")
    root.mkdir(parents=True, exist_ok=True)
    pattern = re.compile(rf"[^/]+/(\d{{8}}T\d{{6}})/pc_f{frequency}kHz\.h5$")
    jobs = []
    for label in ARCHIVES:
        with open_archive(label) as archive:
            members = sorted(info.filename for info in archive.infolist() if pattern.fullmatch(info.filename))
        arms = 4 if label == "Undamaged" else 2
        print(f"{label} {len(members)} timestamps", flush=True)
        if len(members) not in ({322, 323, 324} if arms == 4 else {161, 162}):
            raise ValueError(f"Unexpected number of timestamps for {label}")
        for arm in range(arms):
            low = round(arm * len(members) / arms)
            high = round((arm + 1) * len(members) / arms)
            count = min(per_arm, high - low)
            for sample in range(count):
                index = low + ((2 * sample + 1) * (high - low)) // (2 * count)
                jobs.append((label, members[index], arm, index))

    def fetch(job):
        label, name, arm, index = job
        path = root / name
        with open_archive(label) as archive:
            info = archive.getinfo(name)
            if (not path.exists() or path.stat().st_size != info.file_size
                    or not verify_crc(path, info.CRC)):
                extract_member(archive, name, path)
            with path.open("rb") as handle:
                sha256 = file_digest(handle, "sha256").hexdigest()
            print(f"{label} {index} {name}", flush=True)
            return dict(label=label, member=name, arm=arm, archive_index=index,
                        file_id=ARCHIVES[label][0], crc32=f"{info.CRC:08x}", sha256=sha256)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        rows = list(pool.map(fetch, jobs))
    manifest = root / "manifest.json"
    temporary = manifest.with_suffix(".part")
    temporary.write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
    temporary.replace(manifest)
    return manifest
