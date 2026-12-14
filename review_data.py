"""Frame adapters for the local review player."""
import csv
from dataclasses import dataclass
import hashlib
import io
import mmap
from pathlib import Path
import struct
import tarfile

import numpy as np
from scipy.spatial.transform import Rotation
from player import Clip, G1_JOINTS, Motion, load_motion
from review_tactile import Tactile, IDS, VALUES

NAMES = ("PHUMA", "BONES-SEED", "Humanoid Everyday")


@dataclass(frozen=True)
class Entry:
    dataset: str
    key: str
    variant: str
    offset: int = 0


class Shelves:
    def __init__(self, root):
        self.root = root.resolve()
        self.root.mkdir(exist_ok=True)

    def inside(self, path):
        path = path.resolve()
        if not path.is_relative_to(self.root):
            raise ValueError("Outside the review library")
        return path

    def folder(self, parent, name):
        if not name.strip() or name != Path(name).name or name.startswith(".") or name in NAMES:
            raise ValueError("Choose a single category name")
        path = self.inside(parent / name)
        path.mkdir()
        return path

    def destination(self, category, entry):
        if entry.dataset not in NAMES:
            raise ValueError("Unknown dataset")
        folder = self.inside(category / entry.dataset)
        folder.mkdir(parents=True, exist_ok=True)
        uid = hashlib.sha256(entry.key.encode()).hexdigest()[:16]
        return folder / (Path(entry.key).stem[:80] + "-" + uid)


class Archive:
    """Browse a gzip tar incrementally. Keep seek checkpoints for revisiting clips."""
    def __init__(self, folder, variant):
        import indexed_gzip
        self.variant = variant
        # indexed_gzip otherwise reads 4 * spacing (128 MiB) for a 512-byte tar header.
        self.stream = indexed_gzip.IndexedGzipFile(
            str(folder / (variant + ".tar.gz")), spacing=32*1024**2,
            buffer_size=256*1024, readbuf_size=128*1024, drop_handles=False)
        self.tar = tarfile.open(fileobj=self.stream, mode="r:")
        self.entries = []
        self.done = False
        self.seek_table = None

    def import_index(self,path,complete):
        if complete:
            with path.open("rb") as src:
                if src.read(7) == b"GZIDX\x01\x00":
                    self.seek_table = GzipSeekTable(src)
                    return
        self.stream.import_index(str(path))

    def more(self, count=16):
        limit = len(self.entries) + count
        while not self.done and len(self.entries) < limit:
            item = self.tar.next()
            if item is None:
                self.done = True
            elif item.isfile() and item.name.endswith((".csv", ".bvh")):
                self.entries.append(Entry(NAMES[1], item.name, self.variant, item.offset))

    def read(self, entry):
        if self.seek_table is not None:
            self.seek_table.select(self.stream,entry.offset)
        self.stream.seek(entry.offset)
        with tarfile.open(fileobj=self.stream, mode="r:") as view:
            item = view.next()
            if item.name != entry.key or not item.isfile():
                raise ValueError("Archive member differs from saved selection")
            return view.extractfile(item).read()

    def close(self):
        self.tar.close()
        self.stream.close()
        if self.seek_table is not None:
            self.seek_table.mapping.close()


class GzipSeekTable:
    """Read dictionary windows on demand from a completed indexed_gzip v1 index."""
    point = np.dtype([("compressed","<u8"),("offset","<u8"),("bits","u1"),("window","u1")])

    def __init__(self,src):
        self.mapping = mmap.mmap(src.fileno(),0,access=mmap.ACCESS_READ)
        try:
            self.window_size,count = struct.unpack_from("<II",self.mapping,27)
            self.data_start = 35 + count*self.point.itemsize
            # Copy only the short offset table. The dictionaries stay on disk.
            self.points = np.frombuffer(self.mapping[35:self.data_start],self.point,count)
            flags = self.points["window"]
            if (not count or self.window_size != 32768 or np.any(flags>1)
                    or self.data_start+int(flags.sum())*self.window_size != len(self.mapping)):
                raise ValueError("Invalid completed gzip seek index")
            self.windows = np.cumsum(flags,dtype=np.int64)-flags
            self.selected = None
        except Exception:
            self.mapping.close()
            raise

    def select(self,stream,offset):
        current = max(0,int(self.points["offset"].searchsorted(offset,side="right"))-1)
        if current == self.selected:
            return
        # The first and last points preserve the index bounds. The native reader
        # inflates from the closest preceding point with the original dictionary.
        points = sorted({0,current,len(self.points)-1})
        parts = [self.mapping[:31],struct.pack("<I",len(points)),self.points[points].tobytes()]
        for i in points:
            if self.points["window"][i]:
                start = self.data_start + int(self.windows[i])*self.window_size
                parts.append(self.mapping[start:start+self.window_size])
        stream.import_index(fileobj=io.BytesIO(b"".join(parts)))
        self.selected = current


class RobotRecord:
    def __init__(self, entry, payload):
        clip = Clip(entry.key, entry.variant, "", Path(entry.key).stem)
        if entry.dataset == NAMES[0]:
            self.obj = np.load(io.BytesIO(payload), allow_pickle=True).item()
            self.motion = load_motion(io.BytesIO(payload), clip)
            self.fields = list(self.obj)
        else:
            rows = csv.reader(io.StringIO(payload.decode("utf-8-sig")))
            self.fields = next(rows)
            self.values = np.asarray(list(rows), dtype=float)
            def cols(names):
                return self.values[:, [self.fields.index(n) for n in names]]
            root = cols(["root_translate"+axis for axis in "XYZ"]) / 100
            rot = Rotation.from_euler("xyz", cols(["root_rotate"+a for a in "XYZ"]), degrees=True)
            joints = np.deg2rad(cols([j+"_dof" for j in G1_JOINTS]))
            self.motion = Motion(clip, root, rot.as_quat()[:, [3,0,1,2]], joints, 120)
        self.frames, self.fps = self.motion.frames, self.motion.fps

    def raw(self, frame, field):
        if hasattr(self, "obj"):
            value = np.asarray(self.obj[field])
            return value[frame] if value.ndim and len(value) == self.frames else value
        return self.values[frame, self.fields.index(field)]


class Skeleton:
    def __init__(self, payload):
        hierarchy, motion = payload.decode().split("MOTION", 1)
        stack = []
        self.parents, self.offsets, self.channels, self.fields = [], [], [], []
        names = []
        for line in hierarchy.splitlines():
            words = line.split()
            if not words:
                continue
            tag = words[0]
            if tag in ("ROOT", "JOINT", "End"):
                parent = stack[-1] if stack else -1
                self.parents.append(parent)
                names.append(words[1] if tag != "End" else names[parent]+"_end")
                self.offsets.append(np.zeros(3))
                self.channels.append([])
                stack.append(len(names)-1)
            elif tag == "}":
                stack.pop()
            elif tag == "OFFSET":
                self.offsets[stack[-1]] = np.array(words[1:], float)
            elif tag == "CHANNELS":
                for channel in words[2:]:
                    self.channels[stack[-1]].append((channel, len(self.fields)))
                    self.fields.append(names[stack[-1]]+"."+channel)
        lines = motion.strip().splitlines()
        self.frames = int(lines[0].split(":")[1])
        self.fps = 1/float(lines[1].split(":")[1])
        self.values = np.loadtxt(lines[2:], ndmin=2)
        if self.values.shape != (self.frames, len(self.fields)):
            raise ValueError("BVH frame/channel count mismatch")
        self.names = names
        self.rotations = []
        self.translations = []
        for name, offset, channels in zip(names, self.offsets, self.channels):
            trans = np.tile(offset, (self.frames, 1))
            angles, axes = [], ""
            for channel, index in channels:
                if channel.endswith("position"):
                    axis = "XYZ".index(channel[0])
                    # SOMA exports absolute local hip translations, including the rest offset.
                    if name == "Hips" and names[0] == "Root":
                        trans[:, axis] = self.values[:, index]
                    else:
                        trans[:, axis] += self.values[:, index]
                else:
                    axes += channel[0]
                    angles.append(self.values[:, index])
            self.translations.append(trans)
            self.rotations.append(Rotation.from_euler(axes, np.array(angles).T, degrees=True).as_matrix()
                                  if axes else None)

    def pose(self, frame):
        positions, rotations = [], []
        for i, p in enumerate(self.parents):
            parent_rot = rotations[p] if p >= 0 else np.eye(3)
            positions.append((positions[p] if p >= 0 else 0) + parent_rot @ self.translations[i][frame])
            local = self.rotations[i]
            rotations.append(parent_rot if local is None else parent_rot @ local[frame])
        return np.array(positions), np.array(rotations)

    def points(self, frame):
        return self.pose(frame)[0]

    def raw(self, frame, field):
        return self.values[frame, self.fields.index(field)]


class VideoEpisode:
    """A locally available RGB episode whose robot trajectory is still downloading."""
    fields = ('video.frame_index', 'video.time_s')

    def __init__(self, path):
        import cv2
        cap = cv2.VideoCapture(str(path))
        try:
            self.frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            self.fps = cap.get(cv2.CAP_PROP_FPS)
            if self.frames < 1 or self.fps <= 0:
                raise ValueError(f'无法读取视频时间轴 {path.name}')
        finally:
            cap.release()

    def raw(self, frame, field):
        return frame if field == self.fields[0] else frame / self.fps


class FrameReader:
    def __init__(self, path):
        import pyarrow.parquet as pq
        self.path = path
        self.file = pq.ParquetFile(path)
        self.fields = self.file.schema_arrow.names
        self.frames = self.file.metadata.num_rows
        if not self.frames:
            raise ValueError("Empty episode")
        self.ends = np.cumsum([self.file.metadata.row_group(i).num_rows for i in range(self.file.num_row_groups)])
        self.cached = None

    def scalar(self, frame, field):
        group = int(np.searchsorted(self.ends, frame, side="right"))
        if self.cached != (group, field) or frame < self.batch_start:
            self.batches = self.file.iter_batches(batch_size=8,row_groups=[group],columns=[field])
            self.batch_start = int(self.ends[group-1]) if group else 0
            self.batch = next(self.batches)
            self.cached = (group, field)
        while frame >= self.batch_start + self.batch.num_rows:
            self.batch_start += self.batch.num_rows
            self.batch = next(self.batches)
        return self.batch.column(0)[frame-self.batch_start]

    def raw(self, frame, field):
        return self.scalar(frame,field).as_py()

    def depth(self, frame):
        scalar = self.scalar(frame,"observation.depth.egocentric")
        if not scalar.is_valid:
            return np.empty((0,0),dtype=float)
        rows = scalar.values
        lengths = rows.value_lengths().to_numpy()
        if not len(lengths):
            return np.empty((0,0),dtype=float)
        if not np.all(lengths == lengths[0]):
            raise ValueError("Depth image has inconsistent row lengths")
        return rows.flatten().to_numpy(zero_copy_only=False).reshape(len(rows),int(lengths[0]))


class Episode(FrameReader):
    def __init__(self, path):
        super().__init__(path)
        keys = [k for k in self.fields if k.endswith("_joints") or k in
                ("timestamp", "action", "task_index", "observation.odometry.position", "observation.odometry.quat",
                 IDS, VALUES)]
        self.signals = self.file.read(columns=keys)
        self.tactile = Tactile(self.signals)
        timestamps = np.asarray(self.signals["timestamp"]) if "timestamp" in keys else []
        delta = np.diff(timestamps)
        delta = delta[delta > 0]
        self.fps = 1/float(np.median(delta)) if len(delta) else 30
        self.motion = self.body_motion(path)

    def body_motion(self, path):
        # Published arm_state and leg_state order, before the he2lerobot conversion.
        def matrix(field, width):
            if field not in self.signals.column_names:
                return np.full((self.frames,width),np.nan)
            rows = self.signals[field].to_pylist()
            return np.asarray([r if isinstance(r,list) and len(r)==width else [np.nan]*width
                               for r in rows],dtype=float)
        leg_key = "observation.leg_joints"
        if leg_key not in self.fields:
            return None
        widths = {len(r) for r in self.signals[leg_key].to_pylist() if r}
        if widths not in ({13},{15}):
            return None
        width = next(iter(widths))
        robot = "g1" if width==15 else "h1_2"
        leg = matrix(leg_key,width)
        if robot == "h1_2":
            # The dataset README and Unitree's H1-2 low-level SDK disagree on
            # pitch/roll. Pick the SDK layout only with clip-wide limit evidence.
            def roll_error(left,right):
                l,r = leg[:,left],leg[:,right]
                mask = np.isfinite(l) & np.isfinite(r)
                if not mask.any():
                    return 0.
                return np.median(np.maximum.reduce([np.zeros(mask.sum()),-.43-l[mask],
                                   l[mask]-3.14,-3.14-r[mask],r[mask]-.43]))
            sdk = roll_error(1,7) > .15 and roll_error(2,8) < .03
            self.hip_layout = "SDK 髋序（按限位推定）" if sdk else "发布说明髋序"
            if not sdk:
                leg = leg[:,[0,2,1,3,4,5,6,8,7,9,10,11,12]]
        joints = np.column_stack((leg,matrix("observation.arm_joints",14)))
        self.valid_body = np.isfinite(joints).all(axis=1)
        if not self.valid_body.any():
            return None
        root = matrix("observation.odometry.position",3)
        quat = matrix("observation.odometry.quat",4)  # recorded wxyz
        norms = np.linalg.norm(quat,axis=1)
        self.valid_base = np.isfinite(root).all(axis=1) & np.isfinite(norms) & (norms>1e-8)
        quat[self.valid_base] /= norms[self.valid_base,None]
        quat[~self.valid_base] = [1,0,0,0]
        return Motion(Clip(str(path),robot,"",path.stem),root,quat,joints,self.fps)

    def scalar(self, frame, field):
        if field in self.signals.column_names:
            return self.signals[field][frame]
        return super().scalar(frame, field)
