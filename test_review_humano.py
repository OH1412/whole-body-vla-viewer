import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
import unittest
from zipfile import ZipFile

import numpy as np

from player import RobotScene
from review_humano import HumanoEpisode, JOINT_NAMES, Library, model_path
from viewer_paths import HUMANO


def fake_task(root, suite):
    path = root / "data" / suite / "G1WholebodyPickTeleop.zip"
    path.parent.mkdir(parents=True)
    base = f"train/{suite}/{path.stem}/"
    meta = dict(fps=50, chunks_size=1000, total_episodes=1,
                data_path="data/{episode_index:06d}.parquet",
                video_path="videos/{video_key}/{episode_index:06d}.mp4")
    row = dict(episode_index=0, tasks=["pick up the box"], length=10,
               environment_config=json.dumps({"initial_condition":"open"}))
    with ZipFile(path, "w") as z:
        z.writestr(base+"meta/info.json", json.dumps(meta))
        z.writestr(base+"meta/episodes.jsonl", json.dumps(row))
        z.writestr(base+"data/000000.parquet", b"")
        z.writestr(base+"videos/observation.images.ego_view/000000.mp4", b"")
        z.writestr("eval/id/meta/episodes.jsonl", json.dumps(row))
    return path


class HumanoIndexTests(unittest.TestCase):
    def test_shared_task_names_and_read_only_archive(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            archive = fake_task(root, "basic")
            fake_task(root, "spatial")
            before = archive.read_bytes()
            db = root / "review.sqlite"
            library = Library(root, db)
            library.takes = library.scan(Event())
            self.assertEqual(len(library.takes), 2)
            entries, _ = library.search(None, None, None, ["box"])
            self.assertEqual(library.task_pages(entries), [[entries[0]], [entries[1]]])
            self.assertEqual(library.task_pages([]), [])
            self.assertEqual(library.takes[entries[1].key].number, "#0002")
            self.assertEqual(library.search("spatial", None, None, ["#0002"])[0], entries[1:])
            self.assertEqual(library.search(None, None, None, ["#2", "box"])[0], entries[1:])
            self.assertEqual(library.search("basic", None, None, ["#2"])[0], [])
            clips, _ = library.search("basic", None, None, ["box","open"])
            self.assertEqual(len(clips), 1)
            library.save(clips[0].key, "待复核", 9, "抓取")
            other = Library(root, db)
            other.takes = other.scan(Event())
            other.marks = other.decisions()
            self.assertEqual(other.marks[clips[0].key], ("待复核",9,"抓取"))
            self.assertEqual(other.search(None,None,"待复核",["抓取"])[0], clips)
            self.assertEqual(other.task_pages(clips), [clips])
            self.assertEqual(len(other.search("spatial",None,"未审核",[])[0]), 1)
            other.revision = "another-release"
            self.assertEqual(other.decisions(), {})
            self.assertEqual(before, archive.read_bytes())

    def test_invalid_frame_does_not_replace_saved_mark(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            fake_task(root,"basic")
            library = Library(root, root/"marks.sqlite")
            library.takes = library.scan(Event())
            key = next(iter(library.takes))
            library.save(key, "正常", 0, "")
            with self.assertRaises(ValueError):
                library.save(key, "异常", 10, "越界")
            self.assertEqual(library.decisions()[key], ("正常",0,""))

    @unittest.skipUnless((HUMANO/"data/condition/G1WholebodyConditionAppleToDrawerTeleop.zip").is_file()
                         and (HUMANO/"resources/unitree-g1-urdf.zip").is_file(), "HUMANO sample unavailable")
    def test_real_finger_order_and_video_seek(self):
        with TemporaryDirectory() as directory:
            cache = Path(directory)
            library = Library(HUMANO,cache/"marks.sqlite")
            take = library.scan(Event())["condition/G1WholebodyConditionAppleToDrawerTeleop/episode_000000"]
            scene = RobotScene("g1",model_path(HUMANO,cache),joint_names=JOINT_NAMES)
            self.addCleanup(scene.close)
            record = HumanoEpisode(take)
            self.addCleanup(record.close)
            for index in (0,315,record.frames-1,314,315):
                self.assertEqual(record.video.frame(index).size,(640,360))
                scene.pose(record.motion,index)
                np.testing.assert_allclose(scene.data.qpos,record.arrays["sim.robot_qpos"][index],atol=2e-6)
            self.assertAlmostEqual(record.raw(315,"teleop.right_hand_joints")[4]
                                   - record.raw(314,"teleop.right_hand_joints")[4],1.5)
