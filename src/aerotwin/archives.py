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
            tail = max(0, self.size - 800_000)
            if self.position >= tail:
                self.prefetch(tail, self.size - tail)
            else:
                self.prefetch(self.position, max(65_536, length))
        result = self.buffer[self.position - self.start:stop - self.start]
        self.position = stop
        return result

    def prefetch(self, start, length):
        end = min(self.size, start + length) - 1
        header = f"bytes={start}-{end}"
        for attempt in range(4):
            try:
                # Get a new short-lived signed redirect on every retry.
                request = Request(f"{self.url}?range={start}-{end}&t={time.time_ns()}",
                                  headers={"Range": header, "Accept-Encoding": "identity"})
                with urlopen(request, timeout=35) as response:
                    expected = f"bytes {start}-{end}/{self.size}"
                    if response.status != 206 or response.headers.get("Content-Range") != expected:
                        raise OSError(f"Figshare did not honor {header}")
                    data = response.read(end - start + 1)
                    if len(data) != end - start + 1:
                        raise OSError("Truncated archive response")
                break
            except (OSError, URLError):
                if attempt == 3:
                    raise
                time.sleep(2**attempt)
        self.buffer, self.start = data, start


def open_archive(label, directory=None):
    reader = RangeFile(*ARCHIVES[label])
    if directory is not None:
        reader.start, reader.buffer = directory
    return ZipFile(reader)


def extract_member(archive, name, output: Path):
    """Write atomically after ZIP CRC verification by ZipExtFile."""
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(".part")
    try:
        member = archive.getinfo(name)
        if isinstance(archive.fp, RangeFile):
            # Fetch the whole stored member and allow for ZIP local header fields.
            archive.fp.prefetch(member.header_offset, member.compress_size + 131100)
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


def download(root: Path, per_arm: int = 6, frequency: int = 40, workers: int = 6,
             manifest_name: str = "manifest.json", locked_manifest: Path | None = None):
    """Sample each warming and cooling arm at evenly spaced measurement indices."""
    import json

    if per_arm < 1 or frequency not in range(40, 261, 20) or workers < 1:
        raise ValueError("Use a positive sample/worker count and a published frequency")
    if Path(manifest_name).name != manifest_name or not manifest_name.endswith(".json"):
        raise ValueError("Use a JSON filename for the download manifest")
    locked_rows = json.loads(locked_manifest.read_text(encoding="utf-8")) if locked_manifest else []
    locked = {row["member"]: row for row in locked_rows}
    if locked_manifest and (not locked or len(locked) != len(locked_rows)
                            or any(row["label"] not in ARCHIVES for row in locked_rows)):
        raise ValueError("Use a complete, nonempty pinned archive manifest")
    root.mkdir(parents=True, exist_ok=True)
    pattern = re.compile(rf"[^/]+/(\d{{8}}T\d{{6}})/pc_f{frequency}kHz\.h5$")

    def catalogue(label):
        with open_archive(label) as archive:
            members = sorted(info.filename for info in archive.infolist() if pattern.fullmatch(info.filename))
            directory = archive.fp.start, archive.fp.buffer
        arms = 4 if label == "Undamaged" else 2
        print(f"{label} {len(members)} timestamps", flush=True)
        if len(members) not in ({322, 323, 324} if arms == 4 else {161, 162}):
            raise ValueError(f"Unexpected number of timestamps for {label}")
        boundaries = [round(arm * len(members) / arms) for arm in range(arms + 1)]
        if locked_manifest:
            indices = {member: i for i, member in enumerate(members)}
            pinned = []
            for row in locked_rows:
                if row["label"] != label:
                    continue
                arm, index = row["arm"], row["archive_index"]
                if (indices.get(row["member"]) != index or row["file_id"] != ARCHIVES[label][0]
                        or not 0 <= arm < arms or not boundaries[arm] <= index < boundaries[arm + 1]):
                    raise ValueError(f"Pinned member disagrees with the archive: {row['member']}")
                pinned.append((label, row["member"], row["arm"], row["archive_index"]))
            return label, directory, pinned
        jobs = []
        for arm in range(arms):
            low, high = boundaries[arm:arm + 2]
            count = min(per_arm, high - low)
            for sample in range(count):
                index = low + ((2 * sample + 1) * (high - low)) // (2 * count)
                jobs.append((label, members[index], arm, index))
        return label, directory, jobs

    def fetch(batch):
        label = batch[0][0]
        results = []
        with open_archive(label, directories[label]) as archive:
            for _, name, arm, index in batch:
                path = root / name
                info = archive.getinfo(name)
                if (not path.exists() or path.stat().st_size != info.file_size
                        or not verify_crc(path, info.CRC)):
                    extract_member(archive, name, path)
                with path.open("rb") as handle:
                    sha256 = file_digest(handle, "sha256").hexdigest()
                crc = f"{info.CRC:08x}"
                if locked_manifest and (locked[name]["sha256"] != sha256 or locked[name]["crc32"] != crc):
                    raise ValueError(f"Pinned checksum mismatch in {name}")
                print(f"{label} {index} {name}", flush=True)
                results.append(dict(label=label, member=name, arm=arm, archive_index=index,
                                    file_id=ARCHIVES[label][0], crc32=crc, sha256=sha256))
        return results

    with ThreadPoolExecutor(max_workers=workers) as pool:
        catalogues = list(pool.map(catalogue, ARCHIVES))
        directories = {label: directory for label, directory, _ in catalogues}
        batches = [jobs[start:start + 8] for _, _, jobs in catalogues for start in range(0, len(jobs), 8)]
        # Interleave archives so one slow storage host does not occupy every worker.
        batches.sort(key=lambda batch: (batch[0][3], batch[0][0]))
        rows = [row for batch in pool.map(fetch, batches) for row in batch]
    rows.sort(key=lambda row: (tuple(ARCHIVES).index(row["label"]), row["archive_index"]))
    manifest = root / manifest_name
    temporary = manifest.with_suffix(".part")
    temporary.write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
    temporary.replace(manifest)
    return manifest
