"""Physical curation. Publish a verified copy before changing any archive."""
from dataclasses import asdict
import gzip
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tarfile
import tempfile
import zipfile
import zlib

from review_data import NAMES
from review_catalog import episode_key


def digest(path):
    checksum = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 << 20), b""):
            checksum.update(block)
    return checksum.digest()


def remove_member(path, entry, payload):
    if shutil.disk_usage(path.parent).free < path.stat().st_size + (128 << 20):
        raise OSError("重写源压缩包需要至少一个压缩包大小的临时空间")
    before = path.stat()
    with tempfile.TemporaryDirectory(dir=path.parent, prefix=".review-repack-") as tmp:
        out = Path(tmp) / path.name
        if zipfile.is_zipfile(path):
            with zipfile.ZipFile(path) as z:
                member = z.getinfo(entry.key)
                if member.file_size != len(payload) or member.CRC != zlib.crc32(payload):
                    raise ValueError("Source ZIP changed; reload the sample")
                expected = [(i.filename,i.CRC,i.file_size) for i in z.infolist() if i.filename != entry.key]
                if len(expected) != len(z.infolist())-1:
                    raise ValueError("Archive member missing or ambiguous")
            subprocess.run(["zip","-q","-nw","-d",str(path),entry.key,"--out",str(out)], check=True)
            with zipfile.ZipFile(out) as z:
                if [(i.filename,i.CRC,i.file_size) for i in z.infolist()] != expected:
                    raise ValueError("ZIP verification failed")
        else:
            # Preserve the exact tar stream (including PAX headers and padding).
            with tarfile.open(path, "r:gz") as t:
                t.fileobj.seek(entry.offset)
                info = tarfile.TarInfo.fromtarfile(t)
                if info.name != entry.key or not info.isfile():
                    raise ValueError("Source tar changed; reopen the library")
                if info.size != len(payload) or t.extractfile(info).read() != payload:
                    raise ValueError("Source tar data changed; reload the sample")
                end = info.offset_data + ((info.size+511)//512)*512
            expected = hashlib.sha256()
            with gzip.open(path,"rb") as src, out.open("wb") as dst:
                proc = subprocess.Popen(["pigz","-p","4","-c"], stdin=subprocess.PIPE, stdout=dst)
                try:
                    remaining = entry.offset
                    while remaining:
                        block = src.read(min(4<<20, remaining))
                        if not block:
                            raise EOFError("Incomplete tar")
                        proc.stdin.write(block)
                        expected.update(block)
                        remaining -= len(block)
                    src.seek(end)
                    for block in iter(lambda: src.read(4<<20), b""):
                        proc.stdin.write(block)
                        expected.update(block)
                finally:
                    proc.stdin.close()
                    status = proc.wait()
                if status:
                    raise OSError("pigz failed")
            actual = hashlib.sha256()
            with gzip.open(out, "rb") as src:
                for block in iter(lambda: src.read(4<<20), b""):
                    actual.update(block)
            if actual.digest() != expected.digest():
                raise ValueError("Repacked tar verification failed")
        after = path.stat()
        if (before.st_ino,before.st_mtime_ns,before.st_size) != (after.st_ino,after.st_mtime_ns,after.st_size):
            raise ValueError("Source archive changed during move")
        with out.open("rb") as stream:
            os.fsync(stream.fileno())
        out.replace(path)


def curate(shelves, category, entry, *, bundle=None, archive=None, payload=None, files=()):
    target = shelves.destination(category, entry)
    if bundle is not None:
        bundle = shelves.inside(bundle)
        if bundle == target:
            return target
        if target.exists():
            raise FileExistsError(target)
        bundle.rename(target)
        return target
    # A verified published bundle also allows retry after repack interruption.
    name = Path(entry.key).name
    manifest = dict(entry=asdict(entry), sample=name, videos=[])
    if not target.exists():
        with tempfile.TemporaryDirectory(dir=target.parent, prefix=".review-stage-") as stage:
            draft = Path(stage) / "record"
            draft.mkdir()
            if archive:
                dest = draft / name
                dest.write_bytes(payload)
                if digest(dest) != hashlib.sha256(payload).digest():
                    raise IOError("Sample verification failed")
            else:
                for i, source in enumerate(files):
                    dest = draft / (name if i == 0 else f"{i}-{source.parent.name}-{source.name}")
                    shutil.copy2(source, dest)
                    if digest(source) != digest(dest):
                        raise IOError("Sample verification failed")
                    if i:
                        manifest["videos"].append(dest.name)
            (draft/"record.json").write_text(json.dumps(manifest, ensure_ascii=False))
            for item in draft.iterdir():
                with item.open("rb") as stream:
                    os.fsync(stream.fileno())
            draft.rename(target)
    saved = json.loads((target/"record.json").read_text())
    if saved["entry"]["key"] != entry.key or saved["entry"]["dataset"] != entry.dataset:
        raise FileExistsError(target)
    if entry.dataset != NAMES[0]:
        ledger = shelves.root/".download-exclusions"
        ledger.mkdir(exist_ok=True)
        target_list = ledger/("bones" if archive else "everyday")
        previous = set(target_list.read_text().splitlines()) if target_list.exists() else set()
        previous.add(archive.name if archive else episode_key(entry.key))
        with tempfile.NamedTemporaryFile("w",dir=ledger,delete=False) as tmp:
            tmp.write("\n".join(sorted(previous))+"\n")
            tmp.flush()
            os.fsync(tmp.fileno())
        Path(tmp.name).replace(target_list)
    if archive:
        if digest(target/name) != hashlib.sha256(payload).digest():
            raise IOError("Stored sample differs from source")
        remove_member(archive, entry, payload)
    else:
        destinations = [name, *saved["videos"]]
        if len(files) != len(destinations):
            raise IOError("Video set changed")
        for source, dest in zip(files, destinations):
            if digest(source) != digest(target/dest):
                raise IOError("Stored file differs from source")
        for source in reversed(files):
            source.unlink()
    return target
