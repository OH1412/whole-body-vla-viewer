"""Decode Humanoid Everyday pressure readings into Dex3-1 hardware slots."""
import numpy as np


IDS = "observation.tactile.sensor_id"
VALUES = "observation.tactile.values"
HANDS = "observation.hand_joints"
POSITION = "observation.odometry.position"
QUAT = "observation.odometry.quat"
MIN_PRESSURE = 100000

# Unitree's pressure[12] slot numbers, not indices in the reduced Parquet rows.
PAD = (0, 2, 9, 11)
TIP = (3, 6, 8)
SLOTS = (PAD, TIP, PAD, TIP, PAD, TIP, PAD, PAD, PAD)
POINTS = tuple((hand, packet, slot) for hand in range(2)
               for packet, slots in enumerate(SLOTS) for slot in slots)
PARTS = ("拇指指腹", "拇指指尖", "中指指腹", "中指指尖", "食指指腹", "食指指尖",
         "掌心 · 食指侧", "掌心 · 中央", "掌心 · 中指侧")


def part_name(hand, packet):
    return PARTS[14-packet if hand and packet >= 6 else packet]


def _shifted_sources():
    """Inverse of the inferred 13-float offset in this release (see PLAYER.md)."""
    sources = {}
    for sid in range(1, 19):
        # The three-value rows in the local release are 4/6/8 and 13/15/17.
        extracted = TIP if sid in (4, 6, 8, 13, 15, 17) else PAD
        for column, index in enumerate(extracted):
            packet, slot = divmod((sid-1)*12 + index - 13, 12)
            if packet >= 0 and slot in SLOTS[packet % 9]:
                sources[packet//9, packet%9, slot] = (sid, column)
    return tuple(sources.get(point) for point in POINTS)


SHIFTED = _shifted_sources()
DIRECT = tuple((hand*9+packet+1, SLOTS[packet].index(slot))
               for hand, packet, slot in POINTS)


def _layout(raw, signals):
    # The first five entries reproduce x,z,qw,qy,qz from the SAME odometry row.
    # Never interpret that prefix as pressure or apply a shift just by file name.
    prefix = np.column_stack((raw[:, 0], raw[:, 1, 0]))
    present = (np.isfinite(raw) & (raw >= MIN_PRESSURE)).any(axis=0)
    pattern = np.zeros((18, 4), bool)
    for pair in SHIFTED:
        if pair:
            pattern[pair[0]-1, pair[1]] = True
    if np.array_equal(present, pattern):
        return SHIFTED
    if POSITION in signals.column_names and QUAT in signals.column_names:
        for i in np.flatnonzero(np.isfinite(prefix).all(axis=1))[:32]:
            pos = signals[POSITION][int(i)].as_py()
            quat = signals[QUAT][int(i)].as_py()
            if pos and len(pos) == 3 and quat and len(quat) == 4:
                expected = [pos[0], pos[2], quat[0], quat[2], quat[3]]
                if None not in expected and None not in quat and np.linalg.norm(quat) > .5 and np.allclose(
                        prefix[i], expected, rtol=1e-6, atol=1e-7):
                    return SHIFTED
    # Require a complete pad/tip signature on at least one hand. A single
    # four-value packet cannot by itself establish a channel order.
    tips = np.array([slots == TIP for slots in SLOTS])
    hands = present.reshape(2, 9, 4)
    if (not hands[:, tips, 3].any() and
            (hands[:, ~tips, 3].all(axis=1) & hands[:, tips, 2].all(axis=1)).any()):
        return DIRECT
    return None


class Tactile:
    """Small episode-local cache. The source table stays untouched for raw inspection."""
    def __init__(self, signals):
        n = signals.num_rows
        self.message = ""
        self.sources = None
        self.hands = np.full((n, 14), np.nan)
        if HANDS in signals.column_names:
            for i, row in enumerate(signals[HANDS].to_pylist()):
                if row and len(row) == 14:
                    self.hands[i] = row
                elif row and len(row) == 12:
                    self.message = "这段记录使用 12 关节手，没有 Dex3-1 触觉数据"
                    return
        if not {IDS, VALUES}.issubset(signals.column_names):
            self.message = "当前记录缺少触觉编号或读数"
            return
        raw = np.full((n, 18, 4), np.nan)
        for i, (ids, rows) in enumerate(zip(signals[IDS].to_pylist(), signals[VALUES].to_pylist())):
            if not ids or not rows or len(ids) != len(rows):
                continue
            for sid, row in zip(ids, rows):
                if (sid is not None and 1 <= sid <= 18 and ids.count(sid) == 1
                        and row and len(row) <= 4):
                    raw[i, sid-1, :len(row)] = row
        if not (np.isfinite(raw) & (raw >= MIN_PRESSURE)).any():
            self.message = "当前记录没有有效的 Dex3-1 触觉读数"
            return
        self.sources = _layout(raw, signals)
        if self.sources is None:
            self.message = "无法确认触觉通道排列，请在字段视图中查看原始读数"
            return
        self.raw = np.full((n, len(POINTS)), np.nan)
        for j, pair in enumerate(self.sources):
            if pair:
                self.raw[:, j] = raw[:, pair[0]-1, pair[1]]
        # Unitree specifies >= 100000 as valid and 30000 as absent.
        valid = np.isfinite(self.raw) & (self.raw >= MIN_PRESSURE)
        self.baseline = np.full(len(POINTS), np.nan)
        for j in np.flatnonzero(valid.any(axis=0)):
            self.baseline[j] = np.percentile(self.raw[valid[:, j], j], 10)
        self.delta = np.where(valid, np.maximum(0., self.raw - self.baseline), np.nan)
        if not valid.any():
            self.message = "当前记录没有可定位的触觉读数"
            return
        # Common scale over both hands and all frames. Do not magnify idle noise.
        self.peaks = np.fmax.reduce(self.delta.reshape(n, 2, 33), axis=2)
        self.peak_frame = int(np.nanargmax(self.peaks) // 2)
        self.limit = max(256., float(np.nanmax(self.peaks)))
