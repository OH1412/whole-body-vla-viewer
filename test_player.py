"""Regression checks for pose conversion, named joint mapping, and real PHUMA data.

Run with the same Python selected by play.sh:
  /path/to/existing/python -m unittest discover -s . -p test_player.py -v
"""
import io
from pathlib import Path
import tempfile
import unittest
import xml.etree.ElementTree as ET

import numpy as np

from player import Clip, Dataset, G1_JOINTS, JOINTS, RobotScene, load_motion, resolve_model
from viewer_paths import PHUMA_ZIP


def encoded(obj):
    buffer = io.BytesIO()
    np.save(buffer, obj)
    buffer.seek(0)
    return buffer


def sample(robot="g1"):
    return {
        "root_trans": np.array([[1., 2., .8], [1.1, 2.2, .9]]),
        "root_ori": np.array([[0., 0., 0., 2.], [0., 0., 2., 2.]]),
        "dof_pos": np.arange(2 * len(JOINTS[robot])).reshape(2, -1) * 0.005,
        "fps": 30,
    }


class PoseTests(unittest.TestCase):
    def test_quaternion_order_normalization_and_duration(self):
        obj = sample()
        motion = load_motion(encoded(obj), Clip("test.npy", "g1", "test", "test"))
        np.testing.assert_allclose(motion.quat[0], [1, 0, 0, 0])
        np.testing.assert_allclose(motion.quat[1], [2 ** -.5, 0, 0, 2 ** -.5])
        np.testing.assert_array_equal(motion.root, obj["root_trans"])
        np.testing.assert_array_equal(motion.joints, obj["dof_pos"])
        self.assertAlmostEqual(motion.duration, 2 / 30)

    def test_reject_bad_motion(self):
        variants = []
        obj = sample(); obj["root_ori"][0] = 0; variants.append(obj)
        obj = sample(); obj["root_trans"][0, 0] = np.nan; variants.append(obj)
        obj = sample(); obj["fps"] = 0; variants.append(obj)
        obj = sample(); obj["dof_pos"] = obj["dof_pos"][:, :-1]; variants.append(obj)
        obj = sample(); obj["root_ori"] = obj["root_ori"][:1]; variants.append(obj)
        for obj in variants:
            with self.subTest(obj=obj), self.assertRaises(ValueError):
                load_motion(encoded(obj), Clip("bad.npy", "g1", "test", "bad"))

    def test_joint_mapping_with_deliberately_reversed_model_order(self):
        root = ET.Element("mujoco")
        ET.SubElement(root, "compiler", angle="radian")
        world = ET.SubElement(root, "worldbody")
        pelvis = ET.SubElement(world, "body", name="pelvis")
        ET.SubElement(pelvis, "freejoint", name="root")
        ET.SubElement(pelvis, "geom", type="sphere", size=".05", mass="1")
        for index, name in enumerate(reversed(G1_JOINTS)):
            body = ET.SubElement(pelvis, "body", name=f"body_{index}", pos=f"0 0 {index * .01}")
            ET.SubElement(body, "joint", name=name, axis="0 0 1")
            ET.SubElement(body, "geom", type="sphere", size=".02", mass=".1")
        with tempfile.TemporaryDirectory(prefix="phuma-test-") as temporary:
            path = Path(temporary) / "reordered.xml"
            ET.ElementTree(root).write(path)
            scene = RobotScene("g1", path)
            motion = load_motion(encoded(sample()), Clip("test", "g1", "test", "test"))
            try:
                scene.pose(motion, 1)
                # Independent check: physical model order is the reverse of the dataset order.
                np.testing.assert_allclose(scene.data.qpos[7:], motion.joints[1, ::-1])
                np.testing.assert_allclose(scene.data.qpos[:3], [1.1, 2.2, .9])
                np.testing.assert_allclose(scene.data.qpos[3:7], motion.quat[1])
                scene.pose(motion, 1, in_place=True)
                np.testing.assert_allclose(scene.data.qpos[:3], [.1, .2, .9])
                np.testing.assert_allclose(motion.root[1], [1.1, 2.2, .9])
                scene.pose(motion, -10)
                np.testing.assert_allclose(scene.data.qpos[:3], motion.root[0])
                scene.pose(motion, 100)
                np.testing.assert_allclose(scene.data.qpos[:3], motion.root[-1])
            finally:
                scene.close()


@unittest.skipUnless(PHUMA_ZIP.is_file(), "PHUMA archive is unavailable")
class RealDatasetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dataset = Dataset(PHUMA_ZIP)

    @classmethod
    def tearDownClass(cls):
        cls.dataset.close()

    def test_search_includes_nested_path_and_combines_words(self):
        matches = self.dataset.filter("g1", "fitness", "walking subset_0004")
        self.assertTrue(matches)
        self.assertTrue(all(c.robot == "g1" and c.group == "fitness"
                            and "walking" in c.key.casefold() and "subset_0004" in c.key
                            for c in matches))

    def test_each_robot_and_collection_loads_and_maps_to_real_model(self):
        for robot in JOINTS:
            scene = RobotScene(robot, resolve_model(robot))
            try:
                groups = sorted({c.group for c in self.dataset.by_robot[robot]})
                self.assertGreater(len(groups), 5)
                for group in groups:
                    with self.subTest(robot=robot, collection=group):
                        clips = self.dataset.filter(robot, group)
                        # First and last clips cover different nested paths and clip lengths.
                        for clip in (clips[0], clips[-1]):
                            motion = self.dataset.load(clip)
                            for frame in (0, motion.frames - 1):
                                scene.pose(motion, frame)
                                np.testing.assert_allclose(scene.data.qpos[scene.joint_addresses], motion.joints[frame])
                                self.assertTrue(np.isfinite(scene.data.xpos).all())
            finally:
                scene.close()


if __name__ == "__main__":
    unittest.main()
