"""Build read-only seek and member indexes without unpacking the recordings."""
import fcntl
import json
from pathlib import Path
import sys
import tarfile
from tempfile import TemporaryDirectory

import rapidgzip
from viewer_paths import CACHE, SEED


def build(folder, cache, variant):
    path = folder/(variant+".tar.gz")
    stat = path.stat()
    stamp = [stat.st_size,stat.st_mtime_ns,stat.st_ino]
    cache.mkdir(exist_ok=True,parents=True)
    manifest = cache/(variant+".json")
    filename = variant+"-"+"-".join(map(str,stamp))+".gzidx"
    with (cache/(variant+".lock")).open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if (cache/filename).is_file() and manifest.exists() and json.loads(manifest.read_text())["stamp"] == stamp:
            return
        members = {}
        with TemporaryDirectory(dir=cache) as tmp, rapidgzip.open(path.as_posix(),parallelization=4) as stream:
            with tarfile.open(fileobj=stream,mode="r:") as archive:
                while (item := archive.next()) is not None:
                    if item.isfile() and item.name.endswith((".csv",".bvh")):
                        members[item.name] = item.offset
                        if len(members)%5000 == 0:
                            print(variant,len(members),flush=True)
                    archive.members.clear()
                end = archive.offset
            stream.seek(0,2)
            with (Path(tmp)/filename).open("wb") as out:
                stream.export_index(out)
            current = path.stat()
            if [current.st_size,current.st_mtime_ns,current.st_ino] != stamp:
                raise RuntimeError("Archive changed during indexing")
            (Path(tmp)/filename).replace(cache/filename)
            staged = Path(tmp)/"manifest"
            staged.write_text(json.dumps(dict(stamp=stamp,members=members,offset=end,done=True)))
            staged.replace(manifest)
            print(variant,"complete",len(members),flush=True)


if __name__ == "__main__":
    build(SEED,CACHE/"bones-index/full",sys.argv[1])
