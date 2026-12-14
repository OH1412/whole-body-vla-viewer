"""Paired representations must match the metadata paths, including mirrored clips."""
import io
import importlib.util
import random
from concurrent.futures import CancelledError
from pathlib import Path
import tarfile
import tempfile
from threading import Event
import unittest

import pyarrow as pa
import pyarrow.parquet as pq

from review_data import Entry, Episode, NAMES
from review_pair import paired_paths, PairSource, VARIANTS


class PairedArchiveTest(unittest.TestCase):
    @unittest.skipUnless(importlib.util.find_spec("rapidgzip"),"full index builder unavailable")
    def test_open_reader_switches_to_published_index(self):
        from build_bones_index import build
        variant = "soma_uniform"
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            cache = root/"cache"
            rng = random.Random(42)
            payloads = [rng.randbytes(1024*1024) for _ in range(16)]
            with tarfile.open(root/(variant+".tar.gz"),"w:gz",compresslevel=1) as archive:
                for n,payload in enumerate(payloads):
                    item = tarfile.TarInfo(f"clip_{n}.bvh")
                    item.size = len(payload)
                    archive.addfile(item,io.BytesIO(payload))
            source = PairSource(root,variant,cache)
            source.prepare()
            source.locate("clip_0.bvh",Event())
            build(root,cache/"full",variant)
            for n in (15,3,10,0,9,15):
                entry = source.locate(f"clip_{n}.bvh",Event())
                self.assertEqual(source.archive.read(entry),payloads[n])
            self.assertEqual(source.index.parent,cache/"full")
            self.assertEqual(len(source.indexed_members()),len(payloads))
            source.archive.close()

    def test_h1_hip_layouts_preserve_measured_knee(self):
        for recorded,expected_layout in [([.1,-1.58,-.07],"SDK"),([.1,-.07,-1.58],"发布说明")]:
            episode = Episode.__new__(Episode)
            episode.frames,episode.fps = 2,30
            leg = recorded+[1.28,.28,-.02]+recorded+[1.30,.33,.03,.01]
            episode.signals = pa.table({"observation.leg_joints":[leg,leg],
                                        "observation.arm_joints":[[0.]*14]*2})
            episode.fields = episode.signals.column_names
            motion = episode.body_motion(Path("episode.parquet"))
            self.assertTrue(episode.hip_layout.startswith(expected_layout))
            self.assertEqual(list(motion.joints[0,:4]),[.1,-1.58,-.07,1.28])

    def test_metadata_matching_and_resume(self):
        bvh = (b"HIERARCHY\nROOT Hips\n{\nOFFSET 0 0 0\n"
               b"CHANNELS 6 Xposition Yposition Zposition Zrotation Yrotation Xrotation\n"
               b"}\nMOTION\nFrames: 2\nFrame Time: 0.01\n0 0 0 0 0 0\n1 2 3 0 0 0\n")
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            paths = {v:f"{v}/day/clip_M." + ("csv" if v=="g1" else "bvh") for v in VARIANTS}
            (root/"metadata").mkdir()
            pq.write_table(pa.table({"move_"+v+"_path":[p] for v,p in paths.items()}),
                           root/"metadata"/"test_v004.parquet")
            entry = Entry(NAMES[1],paths["g1"],"g1")
            self.assertEqual(paired_paths(root,entry),paths)
            for variant in VARIANTS[1:]:
                with tarfile.open(root/(variant+".tar.gz"),"w:gz") as tar:
                    for key in [paths[variant].replace("_M.","."),paths[variant]]:
                        item = tarfile.TarInfo(key)
                        item.size = len(bvh)
                        tar.addfile(item,io.BytesIO(bvh))
                for _ in range(2):
                    source = PairSource(root,variant,root/"cache")
                    skel = source.load(paths[variant],root/"library",Event())
                    self.assertEqual(skel.points(1)[0].tolist(),[1.,2.,3.])
                    self.assertEqual(skel.fps,100.)
                    source.save()
                    self.assertIn(paths[variant],source.indexed_members())
                    stop = Event()
                    stop.set()
                    with self.assertRaises(CancelledError):
                        source.load(paths[variant],root/"library",stop)
                    with self.assertRaises(FileNotFoundError):
                        source.load("absent.bvh",root/"library",Event())
                    source.archive.close()
