"""HUMANO v1 training episodes. Original archives are opened read-only."""
from contextlib import closing
from dataclasses import dataclass, replace
from functools import lru_cache
import hashlib
import io
import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np
import pyarrow.parquet as pq

from player import Clip, G1_JOINTS, Motion
from review_data import Entry

SOURCE = "HUMANO"
SUITES = {"basic": "基础", "advanced": "进阶", "spatial": "空间", "object": "物体",
          "movement": "运动", "goal": "目标", "long": "长时序", "condition": "条件"}
GRADES = ("未审核", "正常", "待复核", "异常")
STATE_HAND = ("index_0", "index_1", "middle_0", "middle_1", "thumb_0", "thumb_1", "thumb_2")
ACTION_HAND = ("thumb_0", "thumb_1", "thumb_2", "index_0", "index_1", "middle_0", "middle_1")


def finger_names(side):
    return tuple(f"{side}_hand_{joint}_joint" for joint in STATE_HAND)


# Write each observation to the named MJCF joint. Model, state and target hand orders differ.
JOINT_NAMES = (G1_JOINTS[:22] + finger_names("left") + G1_JOINTS[22:] + finger_names("right"))


def model_path(root, cache):
    relative = Path("robots/g1_sonic/g1_29dof_with_hand.xml")
    source = root / "resources/unitree-g1-urdf.zip"
    if not source.is_file():
        raise FileNotFoundError(f"缺少 HUMANO 的 G1 模型包：{source}")
    stamp = source.stat()
    folder = cache / f"g1-sonic-{stamp.st_mtime_ns}-{stamp.st_size}"
    if not (folder / relative).is_file():
        cache.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=cache) as temp, ZipFile(source) as z:
            staging = Path(temp) / "model"
            for member in z.namelist():
                path = Path(member)
                if path == relative or path.parent == relative.parent / "meshes":
                    z.extract(member, staging)
            if not (staging / relative).is_file():
                raise ValueError(f"模型包中缺少 {relative}")
            try:
                staging.rename(folder)
            except OSError:
                if not (folder / relative).is_file():
                    raise
    return folder / relative


@dataclass(frozen=True)
class Take:
    archive: Path
    episode: int
    frames: int
    fps: float
    instruction: str
    initial: str
    parquet: str
    video: str
    ordinal: int = 0

    @property
    def number(self):
        return f"#{self.ordinal:04d}"

    @property
    def key(self):
        return f"{self.archive.parent.name}/{self.archive.stem}/episode_{self.episode:06d}"

    @property
    def label(self):
        return self.archive.stem.removeprefix("G1Wholebody").removesuffix("Teleop")


@lru_cache(maxsize=128)
def read_index(path, modified):
    prefix = f"train/{path.parent.name}/{path.stem}/"
    result = []
    with ZipFile(path) as z:
        info = json.loads(z.read(prefix + "meta/info.json"))
        fps = float(info["fps"])
        if not np.isfinite(fps) or fps <= 0:
            raise ValueError(f"无效帧率：{path}")
        for line in z.read(prefix + "meta/episodes.jsonl").splitlines():
            row = json.loads(line)
            number = row["episode_index"]
            params = dict(episode_chunk=number // info["chunks_size"], episode_index=number,
                          video_key="observation.images.ego_view")
            parquet = prefix + info["data_path"].format(**params)
            video = prefix + info["video_path"].format(**params)
            z.getinfo(parquet)
            z.getinfo(video)
            config = row.get("environment_config") or {}
            if isinstance(config, str):
                config = json.loads(config)
            result.append(Take(path, number, row["length"], fps, " ".join(row.get("tasks", [])),
                               str(config.get("initial_condition") or ""), parquet, video))
        if len(result) != info["total_episodes"] or len({t.episode for t in result}) != len(result):
            raise ValueError(f"示范清单数量或编号异常：{path}")
    return result


class Library:
    def __init__(self, root, database):
        self.root = root
        self.database = database
        self.takes = {}
        self.marks = {}
        self.revision = root.name

    def scan(self, cancel):
        manifest = self.root / "manifest.json"
        policies = self.root / "data"
        if manifest.is_file():
            self.revision = json.loads(manifest.read_text())["revision"]
        else:
            self.revision = hashlib.sha256(str(self.root).encode()).hexdigest()[:16]
        result = {}
        for suite in SUITES:
            for path in sorted((policies / suite).glob("*.zip")):
                if cancel.is_set():
                    return None
                for take in read_index(path, path.stat().st_mtime_ns):
                    # Number the full library before applying suite, task or review filters.
                    result[take.key] = replace(take, ordinal=len(result) + 1)
        if not result:
            raise FileNotFoundError(f"未找到训练任务包：{policies}。请设置 HUMANO_ROOT。")
        return result

    def decisions(self):
        if not self.database.is_file():
            return {}
        with closing(sqlite3.connect(self.database)) as db:
            rows = db.execute("SELECT sample, grade, frame, note FROM reviews WHERE revision=?",
                              (self.revision,))
            return {key: (grade, frame, note) for key, grade, frame, note in rows}

    def save(self, key, grade, frame, note):
        if grade not in GRADES or not 0 <= frame < self.takes[key].frames:
            raise ValueError("无效的审核等级或帧号")
        self.database.parent.mkdir(exist_ok=True, parents=True)
        with closing(sqlite3.connect(self.database)) as db, db:
            db.execute("""CREATE TABLE IF NOT EXISTS reviews (
                revision TEXT, sample TEXT, grade TEXT, frame INTEGER, note TEXT,
                updated TEXT, PRIMARY KEY (revision, sample))""")
            db.execute("INSERT OR REPLACE INTO reviews VALUES(?,?,?,?,?,CURRENT_TIMESTAMP)",
                       (self.revision, key, grade, frame, note))
        self.marks[key] = (grade, frame, note)

    def search(self, suite, task, grade, words):
        entries, grades = [], {}
        numbers, keywords = set(), []
        for word in words:
            if word.startswith("#") and word[1:].isascii() and word[1:].isdigit():
                numbers.add(word[1:].lstrip("0"))
            else:
                keywords.append(word)
        for key, take in self.takes.items():
            if numbers and str(take.ordinal) not in numbers:
                continue
            if suite and take.archive.parent.name != suite:
                continue
            if task and take.archive.stem != task:
                continue
            value, _, note = self.marks.get(key, (GRADES[0], 0, ""))
            if grade and grade != value:
                continue
            text = f"{key} {take.instruction} {take.initial} {note}".casefold()
            if all(word in text for word in keywords):
                entries.append(Entry(SOURCE, key, "g1"))
                grades[key] = value
        return entries, grades

    def task_pages(self, entries):
        # The same task name can occur in several suites. Each ZIP is one task.
        pages = {}
        for entry in entries:
            archive = self.takes[entry.key].archive
            pages.setdefault(archive, []).append(entry)
        return list(pages.values())


class FrameVideo:
    """Decode on demand, seek from a preceding keyframe, and verify the presentation time."""
    def __init__(self, payload, fps, length):
        import av
        self.container = av.open(io.BytesIO(payload))
        self.stream = self.container.streams.video[0]
        codec = self.stream.cctx if hasattr(self.stream, "cctx") else self.stream.codec_context
        codec.thread_count = 1
        self.fps = fps
        if self.stream.frames not in (0, length):
            self.container.close()
            raise ValueError(f"视频与关节记录帧数不符，轨迹为 {length} 帧")
        self.decoder = self.container.decode(self.stream)
        self.index = -1
        self.image = None

    def frame(self, index):
        if index == self.index:
            return self.image
        if index < self.index or index - self.index > 12:
            pts = int(index / self.fps / self.stream.time_base)
            self.container.seek(pts, stream=self.stream, backward=True)
            self.decoder = self.container.decode(self.stream)
        for frame in self.decoder:
            actual = float(frame.pts * frame.time_base) * self.fps
            if actual < index - .01:
                continue
            if abs(actual - index) > .01:
                break
            self.image = frame.to_image()
            self.index = index
            return self.image
        raise ValueError(f"第一视角视频缺少第 {index} 帧")


class HumanoEpisode:
    def __init__(self, take):
        self.take = take
        self.frames, self.fps = take.frames, take.fps
        with ZipFile(take.archive) as z:
            tasks = f"train/{take.archive.parent.name}/{take.archive.stem}/meta/tasks.jsonl"
            mapping = {row["task_index"]: row["task"] for row in map(json.loads, z.read(tasks).splitlines())}
            fields = ("observation.state", "observation.projected_gravity", "sim.robot_qpos",
                      "action.motion_token", "teleop.left_hand_joints", "teleop.right_hand_joints",
                      "action.wbc", "frame_index", "episode_index", "task_index", "timestamp", "hand_type")
            table = pq.read_table(io.BytesIO(z.read(take.parquet)), columns=list(fields))
            video_bytes = z.read(take.video)
        self.fields = list(fields)
        self.arrays = {k: np.asarray(table[k].to_pylist()) for k in fields}
        if not (len(table) == self.frames > 0
                and np.array_equal(self.arrays["frame_index"], np.arange(self.frames))
                and np.all(self.arrays["episode_index"] == take.episode)
                and np.allclose(self.arrays["timestamp"], np.arange(self.frames)/self.fps,
                                rtol=0, atol=1e-5)):
            raise ValueError(f"示范编号或时间轴不一致：{take.key}")
        if not np.all(self.arrays["hand_type"] == "dex3"):
            raise ValueError(f"当前仅支持 Dex3 示范：{take.key}")
        self.instructions = [mapping[i] for i in self.arrays["task_index"]]
        for key, width in [("observation.state",43), ("sim.robot_qpos",50), ("action.motion_token",64),
                           ("teleop.left_hand_joints",7), ("teleop.right_hand_joints",7)]:
            values = self.arrays[key]
            if values.shape != (self.frames, width) or not np.isfinite(values).all():
                raise ValueError(f"字段维度或数值异常：{key}")
        base = self.arrays["sim.robot_qpos"][:, :7]
        norms = np.linalg.norm(base[:,3:7],axis=1,keepdims=True)
        if np.any(norms < 1e-8):
            raise ValueError("基座四元数无效")
        self.motion = Motion(Clip(take.key, "g1", take.archive.parent.name, take.label),
                             base[:,:3], base[:,3:7]/norms, self.arrays["observation.state"], self.fps)
        self.video = FrameVideo(video_bytes, self.fps, self.frames)

    def close(self):
        self.video.container.close()
        self.video.decoder = None

    def raw(self, frame, field):
        return self.arrays[field][frame].tolist()
