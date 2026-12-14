"""Locate the other representations of a BONES motion without blocking playback."""
import hashlib
import json
from functools import lru_cache
from pathlib import Path
from threading import Lock
from concurrent.futures import CancelledError

from review_data import Archive, Entry, NAMES, RobotRecord, Skeleton

VARIANTS = ("g1", "soma_proportional", "soma_uniform")
LABELS = {"g1":"G1 机器人", "soma_proportional":"SOMA 原始比例", "soma_uniform":"SOMA 统一比例"}


class PairSource:
    def __init__(self, folder, variant, cache):
        self.folder, self.variant, self.cache = folder, variant, cache
        self.lock = Lock()
        self.archive = None
        self.by_key = {}
        self.saved = 0
        self.count = 0

    def manifest(self,stamp):
        name = self.variant+".json"
        full = self.cache/"full"/name
        marker = self.variant+"-"+"-".join(map(str,stamp))+".gzidx"
        return full if full.exists() and (full.parent/marker).exists() else self.cache/name

    def indexed_members(self):
        stat = (self.folder/(self.variant+".tar.gz")).stat()
        stamp = [stat.st_size,stat.st_mtime_ns,stat.st_ino]
        manifest = self.manifest(stamp)
        seek = manifest.parent/(self.variant+"-"+"-".join(map(str,stamp))+".gzidx")
        if manifest.is_file() and seek.is_file():
            data = json.loads(manifest.read_text())
            if data["stamp"] == stamp:
                return data["members"]
        return {}

    def prepare(self):
        path = self.folder/(self.variant+".tar.gz")
        stat = path.stat()
        stamp = [stat.st_size,stat.st_mtime_ns,stat.st_ino]
        selected = self.manifest(stamp)
        if self.archive and self.stamp == stamp and self.index == selected:
            return
        published = None
        if selected.parent != self.cache:
            published = json.loads(selected.read_text())
            if published["stamp"] != stamp:
                selected = self.cache/(self.variant+".json")
                published = None
        if self.archive:
            self.archive.close()
        self.stamp = stamp
        self.archive = Archive(self.folder,self.variant)
        self.by_key = {}
        self.count = self.saved = 0
        self.cache.mkdir(parents=True,exist_ok=True)
        self.index = selected
        # Index filename includes the archive generation so a replacement tar never
        # uses seek points from its predecessor.
        self.seek = selected.parent/(self.variant+"-"+"-".join(map(str,stamp))+".gzidx")
        if self.index.exists() and self.seek.exists():
            data = published or json.loads(self.index.read_text())
            if data["stamp"] == stamp:
                self.archive.import_index(self.seek,complete=self.index.parent != self.cache and data["done"])
                self.by_key = data["members"]
                self.archive.tar.firstmember = None
                self.archive.tar.offset = data["offset"]
                self.archive.done = data["done"]
                self.count = self.saved = len(self.by_key)

    def save(self):
        if self.count == self.saved:
            return
        stage = self.seek.with_suffix(".tmp")
        self.archive.stream.export_index(str(stage))
        stage.replace(self.seek)
        stage = self.index.with_suffix(".tmp")
        stage.write_text(json.dumps(dict(stamp=self.stamp,members=self.by_key,
                                         offset=self.archive.tar.offset,done=self.archive.done)))
        stage.replace(self.index)
        self.saved = self.count

    def load(self, key, library, stop):
        with self.lock:
            if stop.is_set():
                raise CancelledError
            # A moved representation can live in a different review category.
            uid = hashlib.sha256(key.encode()).hexdigest()[:16]
            name = Path(key).stem[:80]+"-"+uid
            for bundle in library.glob("**/BONES-SEED/"+name):
                row = json.loads((bundle/"record.json").read_text())["entry"]
                if row["key"] == key:
                    payload = (bundle/Path(key).name).read_bytes()
                    break
            else:
                self.prepare()
                entry = self.locate(key,stop)
                if entry is None:
                    raise CancelledError
                payload = self.archive.read(entry)
        if stop.is_set():
            raise CancelledError
        return self.decode(key,payload)

    def locate(self,key,stop):
        # Caller holds lock and has checked the archive generation.
        arc = self.archive
        while key not in self.by_key and not arc.done and not stop.is_set():
            if self.index.parent == self.cache and self.manifest(self.stamp) != self.index:
                self.prepare()
                arc = self.archive
                if self.index.parent != self.cache:
                    continue
            arc.more(1)
            self.by_key.update((e.key,e.offset) for e in arc.entries)
            arc.entries.clear()
            arc.tar.members.clear()
            self.count = len(self.by_key)
            if self.count-self.saved >= 2048:
                self.save()
        if self.count-self.saved >= 64 or arc.done:
            self.save()
        if stop.is_set():
            return None
        if key not in self.by_key:
            raise FileNotFoundError(key)
        return Entry(NAMES[1],key,self.variant,self.by_key[key])

    def decode(self,key,payload):
        if self.variant == "g1":
            return RobotRecord(Entry(NAMES[1],key,self.variant),payload)
        return Skeleton(payload)


def seed_table(path):
    stat = path.stat()
    return _read_table(path,stat.st_ino,stat.st_mtime_ns,stat.st_size)


@lru_cache(maxsize=1)
def _read_table(path,inode,mtime,size):
    import pyarrow.parquet as pq
    fields = ["move_"+v+"_path" for v in VARIANTS]
    fields += ["filename","content_props","category","package","content_natural_desc_1"]
    with pq.ParquetFile(path) as file:
        return file.read(columns=[f for f in fields if f in file.schema_arrow.names])


def seed_row(path,entry):
    import pyarrow.compute as pc
    table = seed_table(path)
    return table.filter(pc.equal(table["move_"+entry.variant+"_path"],entry.key))


def paired_paths(folder,entry):
    table = seed_row(next((folder/"metadata").glob("*v004.parquet")),entry)
    if table.num_rows != 1:
        raise ValueError("元数据中无法唯一确定该动作")
    return {v:table["move_"+v+"_path"][0].as_py() for v in VARIANTS}
