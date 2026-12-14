"""Published interaction annotations for the local datasets."""
from dataclasses import dataclass
from functools import lru_cache
import json
import re
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
from viewer_paths import CACHE


@dataclass(frozen=True)
class Note:
    title: str
    description: str
    events: tuple = ()
    props: tuple = ()

    def phase(self, seconds):
        return next((i for i,(start,end,_) in enumerate(self.events)
                     if start <= seconds < end), None)


def prop_name(value):
    return "" if value in (None, "", "0", 0) else str(value)


def grab_note(entry):
    path = Path(entry.key)
    if path.parts[2:3] == ("GRAB",):
        match = re.fullmatch(r"([A-Za-z0-9]+)_(.+)_chunk_[0-9]+",path.stem)
        if match:
            return Note("GRAB 文件名  ·  "+path.stem,match[2].replace("_"," "),props=(match[1],))
    return None


def event_index(path):
    stat = path.stat()
    cache = CACHE/"annotations"
    cache.mkdir(parents=True,exist_ok=True)
    index = cache/f"{stat.st_dev}-{stat.st_ino}-{stat.st_size}-{stat.st_mtime_ns}.sqlite"
    if index.exists():
        return index
    def offsets():
        with path.open("rb") as stream:
            pos = 0
            for line in stream:
                yield json.loads(line)["filename"],pos
                pos += len(line)
    with TemporaryDirectory(dir=cache) as temp:
        staged = Path(temp)/"offsets.sqlite"
        db = sqlite3.connect(staged)
        try:
            db.execute("CREATE TABLE labels (filename TEXT PRIMARY KEY, offset INTEGER NOT NULL) WITHOUT ROWID")
            db.executemany("INSERT OR REPLACE INTO labels VALUES (?,?)",offsets())
            db.commit()
        finally:
            db.close()
        staged.replace(index)
    return index


def seed_note(folder, entry):
    from review_pair import seed_row
    catalog = next((folder/"metadata").glob("*v004.parquet"), None)
    if not catalog:
        return None
    table = seed_row(catalog,entry)
    if table.num_rows != 1:
        return None
    row = table.to_pylist()[0]
    prop = prop_name(row["content_props"])
    if not (prop or row["category"] in ("Object Interaction","Object Manipulation") or row["package"]=="Interactions"):
        return None
    events = []
    path = folder/"metadata"/"seed_metadata_v002_temporal_labels.jsonl"
    if path.is_file():
        db = sqlite3.connect(event_index(path))
        try:
            hit = db.execute("SELECT offset FROM labels WHERE filename=?",(row["filename"],)).fetchone()
        finally:
            db.close()
        if hit is not None:
            with path.open("rb") as stream:
                stream.seek(hit[0])
                for ev in json.loads(stream.readline())["events"]:
                    events.append((float(ev["start_time"]),float(ev["end_time"]),ev["description"]))
    return Note("道具标注  ·  "+prop if prop else "交互类别  ·  "+row["category"],
                row["content_natural_desc_1"] or "",tuple(events),
                tuple(x.strip() for x in prop.split(";") if x.strip()))


@lru_cache(maxsize=2)
def task_notes(path, version):
    with Path(path).open() as stream:
        rows = map(json.loads,stream)
        return {r["task_index"]:Note("任务标注  ·  "+r["task"],r.get("description","")) for r in rows}


@lru_cache(maxsize=2)
def episode_labels(folder, episodes_version, tasks_version):
    with (folder/"tasks.jsonl").open() as stream:
        tasks = {r["task_index"]:r["task"] for r in map(json.loads,stream)}
    with (folder/"episodes.jsonl").open() as stream:
        return {f"episode_{r['episode_index']:06d}":" / ".join(tasks.get(t,"") for t in r.get("tasks",[]))
                for r in map(json.loads,stream)}
