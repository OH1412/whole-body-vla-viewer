"""Checks for the Everyday tactile channels and their MuJoCo attachment points."""
import os
from pathlib import Path
import unittest

import numpy as np
import pyarrow as pa

from review_data import Episode
from review_hand import hand_model, model_path
from review_tactile import (DIRECT, HANDS, IDS, POINTS, POSITION, QUAT,
                            SHIFTED, VALUES, Tactile)


SAMPLE = Path(os.environ.get("VLA_TEST_EPISODE", "")).expanduser()


class TactileTests(unittest.TestCase):
    def test_sparse_shifted_packets_by_id(self):
        # The first five recorded values match the frame's odometry. ID 15
        # is reordered, then absent, then below threshold, then duplicated.
        prefix = [[1., .8, 1., 0.], [0., 30000., 30000., 30000.]]
        row = [100128., 30000., 30000., None]
        signals = pa.table({
            IDS: [[15, 1, 2], [1, 2], [1, 2, 15], [1, 2, 15, 15], [1, 2, 15]],
            VALUES: [[row]+prefix, prefix, prefix+[[99800.]], prefix+[row, row],
                     prefix+[[101128.]]],
            POSITION: [[1., 2., .8]]*5, QUAT: [[1., 0., 0., 0.]]*5,
        })
        data = Tactile(signals)
        self.assertIs(data.sources, SHIFTED)
        j = POINTS.index((1, 4, 2))
        self.assertEqual(data.sources[j], (15, 0))
        self.assertEqual(np.isfinite(data.delta).sum(), 2)
        self.assertTrue(np.isnan(data.delta[1:4]).all())
        self.assertEqual(data.peak_frame, 4)
        self.assertEqual(data.baseline[j], 100228)
        self.assertEqual(data.limit, 900)
        self.assertTrue(np.isnan(data.peaks[:, 0]).all())

    def test_full_packet_layout(self):
        packets = [[100100.+10*i+j for j in range(3 if i%9 in (1,3,5) else 4)]
                   for i in range(18)]
        data = Tactile(pa.table({IDS: [list(range(1, 19))], VALUES: [packets]}))
        self.assertIs(data.sources, DIRECT)
        self.assertEqual(np.isfinite(data.delta).sum(), 66)
        self.assertEqual(data.raw[0, POINTS.index((1, 1, 8))], 100202.)
        self.assertEqual(data.limit, 256)

    def test_missing_and_ambiguous_readings(self):
        for signals in ({HANDS: [[0.]*12]}, {HANDS: [[0.]*14]},
                        {IDS: [[1]], VALUES: [[[30000., None, np.nan]]]},
                        {IDS: [[1]], VALUES: [[[100400.]*4]]}):
            with self.subTest(signals=signals):
                data = Tactile(pa.table(signals))
                self.assertTrue(data.message)
                self.assertIsNone(data.sources)

    def test_mesh_sites(self):
        try:
            path = model_path()
        except FileNotFoundError:
            self.skipTest("No local G1 hand meshes")
        model = hand_model(path)
        self.assertEqual((model.njnt, model.nsite, model.nmesh), (14, 66, 16))
        for point, link in [((0, 1, 8), "left_hand_thumb_2_link"),
                            ((0, 2, 2), "left_hand_middle_0_link"),
                            ((1, 4, 2), "right_hand_index_0_link"),
                            ((1, 6, 11), "right_hand_palm_link")]:
            site = model.site("pt"+str(POINTS.index(point)))
            self.assertEqual(model.body(site.bodyid[0]).name, link)

    @unittest.skipUnless(SAMPLE.is_file(), "Example episode unavailable")
    def test_real_peak_matches_unmodified_parquet(self):
        ep = Episode(SAMPLE)
        data = ep.tactile
        self.assertFalse(data.message)
        i = data.peak_frame
        j = np.nanargmax(data.delta[i])
        sid, column = data.sources[j]
        value = ep.raw(i, VALUES)[ep.raw(i, IDS).index(sid)][column]
        self.assertEqual(value, data.raw[i, j])
        self.assertEqual(max(0., value-data.baseline[j]), np.nanmax(data.delta))
