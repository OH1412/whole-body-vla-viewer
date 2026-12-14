import csv
from pathlib import Path
import tempfile
import unittest

import numpy as np

from adapt_motion import BASE, JOINTS, convert, write_demo
from player import Dataset


class AdapterTests(unittest.TestCase):
    def test_demo_roundtrip(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for robot in JOINTS:
                src = root / (robot + ".csv")
                write_demo(src, robot, 30)
                convert(src, root, robot, 30)
                with self.assertRaises(FileExistsError):
                    convert(src, root, robot, 30)
                dataset = Dataset(root)
                motion = dataset.load(dataset.filter(robot)[0])
                self.assertEqual(motion.joints.shape, (90, len(JOINTS[robot])))
                self.assertAlmostEqual(motion.duration, 3.)
                np.testing.assert_allclose(motion.quat[0], [1, 0, 0, 0])
                self.assertGreater(np.max(motion.joints), .3)

    def test_reordered_columns_in_degrees(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            src = root / "motion.csv"
            names = JOINTS["g1"]
            with src.open("w", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(BASE + names[::-1])
                writer.writerow([1, 2, 3, 0, 0, 1, 1] + list(reversed(range(len(names)))))
            convert(src, root, "g1", 60, degrees=True)
            dataset = Dataset(root)
            motion = dataset.load(dataset.clips[0])
            np.testing.assert_allclose(motion.joints[0], np.deg2rad(np.arange(len(names))))
            np.testing.assert_allclose(motion.quat[0], [2**-.5, 0, 0, 2**-.5])

    def test_reject_missing_fields_and_bad_quaternion(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            src = root / "invalid.csv"
            src.write_text("x,y,z\n0,0,0\n")
            with self.assertRaisesRegex(ValueError, "Missing columns"):
                convert(src, root, "g1", 30)
            columns = BASE + JOINTS["g1"]
            src.write_text(",".join(columns)+"\n"+",".join(["0"]*len(columns))+"\n")
            with self.assertRaisesRegex(ValueError, "zero quaternion"):
                convert(src, root, "g1", 30)
            self.assertFalse((root / "g1").exists())
