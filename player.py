#!/usr/bin/env python3
"""PHUMA motion player. Uses existing MuJoCo, NumPy, Pillow and Python's Tk.

Read motions directly from data.zip, or from an extracted data directory.
All rendering is kinematic: original poses are applied with mj_forward, not mj_step.
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import io
import json
import math
import os
from pathlib import Path, PurePosixPath
import random
import shutil
import subprocess
import sys
import time
from urllib.request import urlopen
import xml.etree.ElementTree as ET
import zipfile

import mujoco
import numpy as np

from viewer_paths import CACHE, PHUMA_ZIP

PHUMA_REVISION = "2faf15b52a3498bfcc3352ecb443dc0b5cd642ac"
MODEL_BASE = f"https://raw.githubusercontent.com/DAVIAN-Robotics/PHUMA/{PHUMA_REVISION}"

# PHUMA's serialized DOFs follow the robot's MJCF depth-first joint order.
# G1 data in this release has all 29 DOFs (the upstream YAML lists only 23).
G1_JOINTS = tuple(
    f"{side}_{joint}_joint"
    for side in ("left", "right")
    for joint in ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll")
) + ("waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint") + tuple(
    f"{side}_{joint}_joint"
    for side in ("left", "right")
    for joint in ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow",
                  "wrist_roll", "wrist_pitch", "wrist_yaw")
)
H1_JOINTS = tuple(
    f"{side}_{joint}_joint"
    for side in ("left", "right")
    for joint in ("hip_yaw", "hip_pitch", "hip_roll", "knee", "ankle_pitch", "ankle_roll")
) + ("torso_joint",) + tuple(
    f"{side}_{joint}_joint"
    for side in ("left", "right")
    for joint in ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow_pitch",
                  "elbow_roll", "wrist_pitch", "wrist_yaw")
)
JOINTS = {"g1": G1_JOINTS, "h1_2": H1_JOINTS}


@dataclass(frozen=True)
class Clip:
    key: str
    robot: str
    group: str
    name: str


@dataclass
class Motion:
    clip: Clip
    root: np.ndarray
    quat: np.ndarray  # normalized MuJoCo wxyz
    joints: np.ndarray
    fps: float

    @property
    def frames(self):
        return len(self.root)

    @property
    def duration(self):
        return self.frames / self.fps


class Dataset:
    def __init__(self, path):
        self.path = Path(path).expanduser().resolve()
        self.archive = None
        if self.path.is_file() and zipfile.is_zipfile(self.path):
            self.archive = zipfile.ZipFile(self.path)
            names = self.archive.namelist()
        elif self.path.is_dir():
            names = (p.relative_to(self.path).as_posix() for p in self.path.rglob("*.npy"))
        else:
            raise ValueError(f"Dataset not found: {self.path}")
        clips = []
        for name in names:
            parts = PurePosixPath(name).parts
            robot = next((r for r in JOINTS if r in parts), None)
            if robot is None or not name.endswith(".npy"):
                continue
            index = parts.index(robot)
            group = parts[index + 1] if len(parts) > index + 2 else "other"
            clips.append(Clip(name, robot, group, PurePosixPath(name).stem))
        self.clips = sorted(clips, key=lambda c: (c.robot, c.group, c.name.casefold()))
        self.by_robot = {r: [c for c in self.clips if c.robot == r] for r in JOINTS}
        if not self.clips:
            self.close()
            raise ValueError(f"No PHUMA .npy motions found in {self.path}")

    def filter(self, robot, group="All", text=""):
        words = text.casefold().split()
        return [c for c in self.by_robot.get(robot, [])
                if (group == "All" or c.group == group)
                and all(word in c.key.casefold() for word in words)]

    def load(self, clip):
        if self.archive is not None:
            source = io.BytesIO(self.archive.read(clip.key))
        else:
            source = self.path / clip.key
        return load_motion(source, clip)

    def close(self):
        if self.archive:
            self.archive.close()


def load_motion(source, clip):
    # PHUMA stores a pickled NumPy dictionary; only load trusted dataset files.
    obj = np.load(source, allow_pickle=True)
    if not isinstance(obj, np.ndarray) or obj.shape != ():
        raise ValueError("Expected a PHUMA NumPy dictionary")
    obj = obj.item()
    if not isinstance(obj, dict):
        raise ValueError("Expected a PHUMA dictionary")
    arrays = {k: np.asarray(obj[k], dtype=np.float64)
              for k in ("root_trans", "root_ori", "dof_pos")}
    root, quat, joints = (arrays[k] for k in ("root_trans", "root_ori", "dof_pos"))
    if root.ndim != 2 or root.shape[1] != 3 or not len(root):
        raise ValueError("root_trans must have shape (frames, 3), with at least one frame")
    if quat.shape != (len(root), 4):
        raise ValueError("root_ori must have shape (frames, 4)")
    if joints.shape != (len(root), len(JOINTS[clip.robot])):
        raise ValueError(f"{clip.robot} requires {len(JOINTS[clip.robot])} DOFs; got {joints.shape}")
    if not all(np.isfinite(a).all() for a in arrays.values()):
        raise ValueError("Motion contains non-finite values")
    fps = float(obj["fps"])
    if not math.isfinite(fps) or fps <= 0:
        raise ValueError(f"Invalid FPS: {fps}")
    norms = np.linalg.norm(quat, axis=1, keepdims=True)
    if (norms < 1e-10).any():
        raise ValueError("Motion contains a zero quaternion")
    return Motion(clip, root, (quat / norms)[:, [3, 0, 1, 2]], joints, fps)


def local_model(robot):
    override = os.environ.get(f"PHUMA_{robot.upper()}_MODEL")
    if override:
        path = Path(override).expanduser()
        if not path.is_file():
            raise ValueError(f"Model override not found: {path}")
        return path
    if robot == "g1":
        for repo in (Path.home() / "humanoid_robot/GR00T-WholeBodyControl",
                     Path.home() / "GR00T-WholeBodyControl"):
            for rel in ("motionbricks/assets/skeletons/g1/g1_29dof.xml",
                        "gear_sonic_deploy/g1/g1_29dof.xml"):
                path = repo / rel
                if path.is_file():
                    return path
    cache = CACHE / "models" / robot / "custom.xml"
    return cache if cache.is_file() else None


def download_model(robot):
    """Download missing model assets, never Python packages. Reuse completed files."""
    target = CACHE / "models" / robot
    target.mkdir(parents=True, exist_ok=True)
    remote = f"{MODEL_BASE}/asset/humanoid_model/{robot}"

    def fetch(url, path):
        if path.is_file() and path.stat().st_size:
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        error = None
        for attempt in range(3):
            try:
                with urlopen(url, timeout=40) as response:
                    payload = response.read()
                tmp = path.with_suffix(path.suffix + ".part")
                tmp.write_bytes(payload)
                tmp.replace(path)
                return
            except OSError as exc:
                error = exc
                if attempt < 2:
                    time.sleep(0.5)
        raise RuntimeError(f"Could not download {url}: {error}")

    # Keep the final marker absent until every referenced mesh is available.
    draft = target / "custom.download.xml"
    fetch(f"{remote}/custom.xml", draft)
    root = ET.parse(draft).getroot()
    meshes = sorted({e.attrib["file"] for e in root.findall("./asset/mesh")})
    print(f"Preparing {robot}: {len(meshes)} model assets (cached files are reused)", flush=True)
    with ThreadPoolExecutor(max_workers=6) as pool:
        futures = [pool.submit(fetch, f"{remote}/meshes/{name}", target / "meshes" / name)
                   for name in meshes]
        for future in futures:
            future.result()
    fetch(f"{MODEL_BASE}/LICENSE", target / "LICENSE")
    final = target / "custom.xml"
    shutil.copyfile(draft, final)
    (target / "source.json").write_text(json.dumps({
        "repository": "https://github.com/DAVIAN-Robotics/PHUMA",
        "revision": PHUMA_REVISION, "robot": robot,
    }, indent=2) + "\n")
    return final


def resolve_model(robot, explicit=None):
    if explicit:
        return Path(explicit).expanduser().resolve()
    return local_model(robot) or download_model(robot)


def close_renderer(renderer):
    # When two MuJoCo windows coexist, closing one with the other's GL context
    # current can delete the other window's textures and framebuffers.
    context = getattr(renderer, "_gl_context", None)
    if context is not None:
        context.make_current()
    renderer.close()


class RobotScene:
    def __init__(self, robot, path, *, joint_names=None):
        self.robot = robot
        self.path = Path(path).resolve()
        # Build an in-memory scene with absolute asset paths, leaving the model untouched.
        root = ET.parse(self.path).getroot()
        compiler = root.find("compiler")
        if compiler is None:
            compiler = ET.SubElement(root, "compiler")
        for key in ("meshdir", "texturedir"):
            compiler.set(key, str((self.path.parent / compiler.get(key, "")).resolve()))
        for include in root.findall(".//include"):
            include.set("file", str((self.path.parent / include.attrib["file"]).resolve()))
        visual = root.find("visual")
        if visual is None:
            visual = ET.SubElement(root, "visual")
        global_vis = visual.find("global")
        if global_vis is None:
            global_vis = ET.SubElement(visual, "global")
        global_vis.set("offwidth", "1600")
        global_vis.set("offheight", "1200")
        headlight = visual.find("headlight")
        if headlight is None:
            headlight = ET.SubElement(visual, "headlight")
        headlight.set("ambient", "0.5 0.5 0.5")
        headlight.set("diffuse", "0.8 0.8 0.8")
        asset = root.find("asset")
        if asset is None:
            asset = ET.SubElement(root, "asset")
        if not any(texture.get("type") == "skybox" for texture in asset.findall("texture")):
            ET.SubElement(asset, "texture", type="skybox", builtin="gradient",
                          rgb1="0.18 0.24 0.32", rgb2="0.07 0.1 0.15", width="512", height="3072")
        ET.SubElement(asset, "texture", name="phuma_floor_tex", type="2d", builtin="checker",
                      rgb1="0.16 0.19 0.24", rgb2="0.22 0.26 0.31", width="512", height="512")
        ET.SubElement(asset, "material", name="phuma_floor_mat", texture="phuma_floor_tex",
                      texrepeat="10 10", texuniform="true", reflectance="0.08")
        world = root.find("worldbody")
        if world is None:
            world = ET.SubElement(root, "worldbody")
        ET.SubElement(world, "light", pos="0 0 6", dir="0 0 -1", directional="true")
        ET.SubElement(world, "geom", name="phuma_floor", type="plane", size="0 0 0.1",
                      material="phuma_floor_mat", group="2")
        self.model = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
        self.data = mujoco.MjData(self.model)
        self.joint_names = JOINTS[robot] if joint_names is None else joint_names
        addresses = []
        for name in self.joint_names:
            jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, name)
            if jid < 0:
                raise ValueError(f"Model {self.path} is missing joint {name}")
            if int(self.model.jnt_type[jid]) not in (int(mujoco.mjtJoint.mjJNT_HINGE),
                                                    int(mujoco.mjtJoint.mjJNT_SLIDE)):
                raise ValueError(f"Expected a scalar joint: {name}")
            addresses.append(self.model.jnt_qposadr[jid])
        self.joint_addresses = np.asarray(addresses)
        free = np.flatnonzero(self.model.jnt_type == mujoco.mjtJoint.mjJNT_FREE)
        if len(free) != 1:
            raise ValueError("The model must have exactly one floating base")
        self.root_address = int(self.model.jnt_qposadr[free[0]])
        self.pelvis_id = int(self.model.jnt_bodyid[free[0]])
        self.option = mujoco.MjvOption()
        # Source robots have separate collision and visual geoms; show the meshes once.
        self.option.geomgroup[:] = [0, 1, 1, 0, 0, 0]
        self.camera = mujoco.MjvCamera()
        self.camera.type = mujoco.mjtCamera.mjCAMERA_FREE
        self.camera.distance = 3.0 if robot == "g1" else 3.8
        self.camera.azimuth = 135
        self.camera.elevation = -18
        self.renderer = None
        self.render_size = None

    def pose(self, motion, frame, in_place=False):
        frame = max(0, min(int(frame), motion.frames - 1))
        self.data.qpos[:] = self.model.qpos0
        offset = motion.root[0, :2] if in_place else np.zeros(2)
        a = self.root_address
        self.data.qpos[a:a + 3] = motion.root[frame]
        self.data.qpos[a:a + 2] -= offset
        self.data.qpos[a + 3:a + 7] = motion.quat[frame]
        self.data.qpos[self.joint_addresses] = motion.joints[frame]
        self.data.qvel[:] = 0
        self.data.time = frame / motion.fps
        mujoco.mj_forward(self.model, self.data)

    def center(self):
        self.camera.lookat[:] = self.data.xpos[self.pelvis_id]

    def draw(self, width, height, motion=None, frame=0, trail=False, in_place=False):
        width, height = max(64, min(1600, width)), max(64, min(1200, height))
        if self.render_size != (width, height):
            if self.renderer:
                close_renderer(self.renderer)
            self.renderer = mujoco.Renderer(self.model, height=height, width=width, max_geom=3000)
            self.render_size = (width, height)
        self.renderer.update_scene(self.data, camera=self.camera, scene_option=self.option)
        if trail and motion is not None:
            scene = self.renderer.scene
            positions = motion.root[:frame + 1].copy()
            if in_place:
                positions[:, :2] -= motion.root[0, :2]
            positions[:, 2] = 0.015
            # Draw at most 400 segments, even for very long external clips.
            step = max(1, math.ceil((len(positions) - 1) / 400))
            for i in range(step, len(positions), step):
                if scene.ngeom >= scene.maxgeom:
                    break
                geom = scene.geoms[scene.ngeom]
                mujoco.mjv_initGeom(geom, mujoco.mjtGeom.mjGEOM_CAPSULE,
                                   np.zeros(3), np.zeros(3), np.eye(3).ravel(),
                                   np.array([0.2, 0.85, 0.9, 0.85], dtype=np.float32))
                mujoco.mjv_connector(geom, mujoco.mjtGeom.mjGEOM_CAPSULE, 0.008,
                                    positions[i - step], positions[i])
                scene.ngeom += 1
        return self.renderer.render()

    def close(self):
        if self.renderer:
            close_renderer(self.renderer)
            self.renderer = None


class Player:
    PAGE_SIZE = 250
    BG = "#10161f"
    PANEL = "#18212e"
    TEXT = "#e5edf7"
    MUTED = "#95a8bc"
    ACCENT = "#54d6dc"

    def __init__(self, dataset, args):
        import tkinter as tk
        from tkinter import ttk
        from PIL import Image, ImageTk
        self.tk, self.ttk = tk, ttk
        self.Image, self.ImageTk = Image, ImageTk
        self.dataset, self.args = dataset, args
        self.root = tk.Tk()
        self.root.title("PHUMA · Motion Player")
        self.root.geometry("1500x940")
        self.root.minsize(1280, 780)
        self.root.configure(bg=self.BG)
        self.root.protocol("WM_DELETE_WINDOW", self.close)
        self.motion = None
        self.scene = None
        self.scene_cache = {}
        self.position = 0.0
        self.playing = not args.paused
        self.filtered = []
        self.page = 0
        self.page_clips = []
        self._updating_scale = False
        self._filter_job = None
        self._last_tick = time.perf_counter()
        self._last_info = 0.0
        self._drag = None
        self._closed = False
        self._download = None
        self._download_pool = ThreadPoolExecutor(max_workers=1)
        self.robot = tk.StringVar(value=args.robot)
        self.group = tk.StringVar(value="All")
        self.query = tk.StringVar(value=args.search)
        self.speed = tk.StringVar(value="1.0")
        self.loop = tk.BooleanVar(value=True)
        self.auto_next = tk.BooleanVar(value=False)
        self.follow = tk.BooleanVar(value=True)
        self.in_place = tk.BooleanVar(value=False)
        self.trail = tk.BooleanVar(value=True)
        self.status = tk.StringVar(value="Loading dataset…")
        self._build()
        self._bind()
        self.change_robot(load=False)
        initial = self.filtered[0] if self.filtered else None
        if args.clip:
            initial = self.find_clip(args.clip)
        if initial:
            self.load_clip(initial)
        if args.smoke_test_seconds:
            self.root.after(int(args.smoke_test_seconds * 1000), self.close)
        self.root.after(10, self.tick)

    def _build(self):
        tk, ttk = self.tk, self.ttk
        style = ttk.Style(self.root)
        style.theme_use("clam")
        style.configure(".", background=self.PANEL, foreground=self.TEXT, font=("DejaVu Sans", 10))
        style.configure("TFrame", background=self.BG)
        style.configure("TLabel", background=self.BG)
        style.configure("Muted.TLabel", foreground=self.MUTED)
        style.configure("Title.TLabel", font=("DejaVu Sans", 22, "bold"), foreground=self.ACCENT)
        style.configure("TButton", padding=(10, 6), background="#26364a", borderwidth=0)
        style.map("TButton", background=[("active", "#38516b")])
        style.configure("TCheckbutton", background=self.BG)
        style.map("TCheckbutton", background=[("active", self.BG)])
        style.configure("TEntry", fieldbackground="#223043", insertcolor=self.TEXT, padding=6)
        style.configure("TCombobox", fieldbackground="#223043", background="#26364a", padding=5)
        style.map("TCombobox", fieldbackground=[("readonly", "#223043")],
                  foreground=[("readonly", self.TEXT)], selectbackground=[("readonly", "#223043")])
        style.configure("Treeview", background=self.PANEL, fieldbackground=self.PANEL,
                        foreground=self.TEXT, rowheight=21)
        style.configure("Treeview.Heading", background="#26364a", foreground=self.TEXT)
        style.configure("Horizontal.TScale", background=self.BG, troughcolor="#26364a")
        self.root.option_add("*TCombobox*Listbox.background", self.PANEL)
        self.root.option_add("*TCombobox*Listbox.foreground", self.TEXT)

        top = ttk.Frame(self.root, padding=(18, 12))
        top.pack(fill="x")
        ttk.Label(top, text="PHUMA", style="Title.TLabel").pack(side="left")
        ttk.Label(top, text="  /  Motion Player", font=("DejaVu Sans", 14)).pack(side="left")
        ttk.Label(top, text=f"{len(self.dataset.clips):,} clips  ·  MuJoCo {mujoco.__version__}",
                  style="Muted.TLabel").pack(side="right")
        body = ttk.Frame(self.root, padding=(16, 0))
        body.pack(fill="both", expand=True)
        left = ttk.Frame(body, width=365)
        left.pack(side="left", fill="y", padx=(0, 12))
        left.pack_propagate(False)
        filters = ttk.Frame(left)
        filters.pack(fill="x")
        ttk.Label(filters, text="Robot").grid(row=0, column=0, sticky="w")
        ttk.Label(filters, text="Collection").grid(row=0, column=1, sticky="w", padx=(10, 0))
        self.robot_box = ttk.Combobox(filters, textvariable=self.robot, values=list(JOINTS),
                                     state="readonly", width=9)
        self.robot_box.grid(row=1, column=0, sticky="ew", pady=(4, 10))
        self.robot_box.bind("<<ComboboxSelected>>", lambda e: self.change_robot())
        self.group_box = ttk.Combobox(filters, textvariable=self.group, state="readonly", width=23)
        self.group_box.grid(row=1, column=1, sticky="ew", padx=(10, 0), pady=(4, 10))
        self.group_box.bind("<<ComboboxSelected>>", lambda e: self.apply_filter())
        filters.columnconfigure(1, weight=1)
        ttk.Label(left, text="Search motions", style="Muted.TLabel").pack(anchor="w")
        search = ttk.Entry(left, textvariable=self.query)
        search.pack(fill="x", pady=(4, 6))
        search.bind("<Return>", lambda e: self.apply_filter())
        self.query.trace_add("write", self.queue_filter)
        self.count_label = ttk.Label(left, style="Muted.TLabel")
        self.count_label.pack(anchor="w", pady=(0, 6))
        list_frame = ttk.Frame(left)
        list_frame.pack(fill="both", expand=True)
        self.listbox = tk.Listbox(list_frame, bg=self.PANEL, fg=self.TEXT, borderwidth=0,
                                  highlightthickness=0, selectbackground="#285e73",
                                  selectforeground="#ffffff", activestyle="none",
                                  exportselection=False, font=("DejaVu Sans", 9))
        self.listbox.grid(row=0, column=0, sticky="nsew")
        bar = ttk.Scrollbar(list_frame, command=self.listbox.yview)
        bar.grid(row=0, column=1, sticky="ns")
        horizontal = ttk.Scrollbar(list_frame, orient="horizontal", command=self.listbox.xview)
        horizontal.grid(row=1, column=0, sticky="ew")
        list_frame.rowconfigure(0, weight=1)
        list_frame.columnconfigure(0, weight=1)
        self.listbox.configure(xscrollcommand=horizontal.set)
        self.listbox.configure(yscrollcommand=bar.set)
        self.listbox.bind("<<ListboxSelect>>", self.select_clip)
        self.listbox.bind("<Return>", self.select_clip)
        pages = ttk.Frame(left)
        pages.pack(fill="x", pady=6)
        ttk.Button(pages, text="‹ Page", command=lambda: self.turn_page(-1)).pack(side="left")
        self.page_label = ttk.Label(pages, style="Muted.TLabel")
        self.page_label.pack(side="left", expand=True)
        ttk.Button(pages, text="Page ›", command=lambda: self.turn_page(1)).pack(side="right")
        actions = ttk.Frame(left)
        actions.pack(fill="x", pady=(4, 8))
        ttk.Button(actions, text="Random", command=self.random_clip).pack(side="left", expand=True, fill="x")
        ttk.Button(actions, text="Open .npy", command=self.open_file).pack(side="left", expand=True, fill="x", padx=(6, 0))
        self.joint_tree = ttk.Treeview(left, columns=("angle",), height=8, selectmode="none")
        self.joint_tree.heading("#0", text="Joint")
        self.joint_tree.heading("angle", text="Radians")
        self.joint_tree.column("#0", width=245)
        self.joint_tree.column("angle", width=80, anchor="e")
        self.joint_tree.pack(fill="x", pady=(0, 4))

        right = ttk.Frame(body)
        right.pack(side="left", fill="both", expand=True)
        self.name_label = ttk.Label(right, text="Select a motion", font=("DejaVu Sans", 12, "bold"),
                                    wraplength=900)
        self.name_label.pack(anchor="w", pady=(0, 6))
        self.meta_label = ttk.Label(right, style="Muted.TLabel")
        self.meta_label.pack(anchor="w", pady=(0, 8))
        self.canvas = tk.Canvas(right, bg="#111923", highlightthickness=0, height=590)
        self.canvas.pack(fill="both", expand=True)
        self.image_item = self.canvas.create_image(0, 0, anchor="nw")
        self.frame_label = ttk.Label(right)
        self.frame_label.pack(anchor="w", pady=(8, 2))
        self.timeline = ttk.Scale(right, from_=0, to=1, command=self.seek)
        self.timeline.pack(fill="x", pady=(2, 7))
        controls = ttk.Frame(right)
        controls.pack(fill="x")
        for text, command in (("|‹", self.restart), ("‹ Clip", lambda: self.adjacent(-1)),
                              ("−1 frame", lambda: self.step(-1))):
            ttk.Button(controls, text=text, command=command).pack(side="left", padx=(0, 5))
        self.play_button = ttk.Button(controls, text="Pause" if self.playing else "Play", command=self.toggle)
        self.play_button.pack(side="left", padx=(0, 5))
        ttk.Button(controls, text="+1 frame", command=lambda: self.step(1)).pack(side="left", padx=(0, 5))
        ttk.Button(controls, text="Clip ›", command=lambda: self.adjacent(1)).pack(side="left", padx=(0, 12))
        ttk.Label(controls, text="Speed").pack(side="left")
        speed = ttk.Combobox(controls, textvariable=self.speed, values=("0.1", "0.25", "0.5", "1.0", "1.5", "2.0", "4.0"),
                             width=5, state="readonly")
        speed.pack(side="left", padx=(5, 0))
        options = ttk.Frame(right)
        options.pack(fill="x", pady=8)
        for text, variable in (("Loop", self.loop), ("Auto next", self.auto_next),
                               ("Follow", self.follow), ("Center XY", self.in_place), ("Root trail", self.trail)):
            ttk.Checkbutton(options, text=text, variable=variable).pack(side="left", padx=(0, 9))
        ttk.Button(options, text="Reset view", command=self.reset_camera).pack(side="right")
        ttk.Button(options, text="Screenshot", command=self.screenshot).pack(side="right", padx=6)
        ttk.Label(right, text="Space: play/pause  ·  ←/→: frame  ·  Shift+←/→: 10 frames  ·  J/L: clip  ·  R: reset view\n"
                  "Drag: orbit  ·  Right-drag / Shift-drag: pan  ·  Scroll: zoom", style="Muted.TLabel").pack(anchor="w", pady=(0, 4))
        ttk.Label(self.root, textvariable=self.status, style="Muted.TLabel", padding=(18, 7)).pack(fill="x")

    def _bind(self):
        self.root.bind("<space>", lambda e: self.shortcut(e, self.toggle))
        self.root.bind("<Left>", lambda e: self.shortcut(e, lambda: self.step(-1)))
        self.root.bind("<Right>", lambda e: self.shortcut(e, lambda: self.step(1)))
        self.root.bind("<Shift-Left>", lambda e: self.shortcut(e, lambda: self.step(-10)))
        self.root.bind("<Shift-Right>", lambda e: self.shortcut(e, lambda: self.step(10)))
        self.root.bind("<Home>", lambda e: self.shortcut(e, self.restart))
        self.root.bind("j", lambda e: self.shortcut(e, lambda: self.adjacent(-1)))
        self.root.bind("l", lambda e: self.shortcut(e, lambda: self.adjacent(1)))
        self.root.bind("r", lambda e: self.shortcut(e, self.reset_camera))
        for button in (1, 2, 3):
            self.canvas.bind(f"<ButtonPress-{button}>", self.drag_start)
            self.canvas.bind(f"<B{button}-Motion>", self.drag_move)
        self.canvas.bind("<Button-4>", lambda e: self.zoom(-1))
        self.canvas.bind("<Button-5>", lambda e: self.zoom(1))
        self.canvas.bind("<MouseWheel>", lambda e: self.zoom(-e.delta / 120))

    def shortcut(self, event, function):
        if isinstance(self.root.focus_get(), (self.ttk.Entry, self.ttk.Combobox)):
            return None
        function()
        return "break"

    def queue_filter(self, *unused):
        if self._filter_job:
            self.root.after_cancel(self._filter_job)
        self._filter_job = self.root.after(220, self.apply_filter)

    def change_robot(self, load=True):
        groups = sorted({c.group for c in self.dataset.by_robot[self.robot.get()]})
        self.group_box.configure(values=["All"] + groups)
        if self.group.get() not in groups:
            self.group.set("All")
        self.apply_filter(load=load)

    def apply_filter(self, load=False):
        self._filter_job = None
        self.filtered = self.dataset.filter(self.robot.get(), self.group.get(), self.query.get())
        self.page = 0
        self.fill_page()
        if load and self.filtered:
            self.load_clip(self.filtered[0])

    def fill_page(self):
        start = self.page * self.PAGE_SIZE
        self.page_clips = self.filtered[start:start + self.PAGE_SIZE]
        self.listbox.delete(0, "end")
        for clip in self.page_clips:
            relative = clip.key.split(f"/{clip.robot}/", 1)[-1]
            self.listbox.insert("end", relative.removesuffix(".npy"))
        self.count_label.configure(text=f"{len(self.filtered):,} matching clips")
        pages = max(1, math.ceil(len(self.filtered) / self.PAGE_SIZE))
        self.page_label.configure(text=f"{self.page + 1} / {pages}")
        self.highlight_current()

    def highlight_current(self):
        self.listbox.selection_clear(0, "end")
        if self.motion and self.motion.clip in self.page_clips:
            index = self.page_clips.index(self.motion.clip)
            self.listbox.selection_set(index)
            self.listbox.see(index)

    def turn_page(self, amount):
        pages = max(1, math.ceil(len(self.filtered) / self.PAGE_SIZE))
        self.page = max(0, min(pages - 1, self.page + amount))
        self.fill_page()

    def select_clip(self, event=None):
        selected = self.listbox.curselection()
        if selected:
            self.load_clip(self.page_clips[selected[0]])

    def find_clip(self, text):
        exact = next((c for c in self.dataset.clips if c.key == text or c.name == text), None)
        if exact:
            return exact
        matches = self.dataset.filter(self.robot.get(), text=text)
        if not matches:
            raise ValueError(f"No motion matching {text!r}")
        return matches[0]

    def load_clip(self, clip, motion=None):
        try:
            if clip.robot not in self.scene_cache:
                explicit = self.args.model if clip.robot == self.args.robot else None
                path = Path(explicit) if explicit else local_model(clip.robot)
                if path is None:
                    if self._download is None:
                        self.status.set(f"Downloading official {clip.robot} model assets; existing packages are reused…")
                        future = self._download_pool.submit(download_model, clip.robot)
                        self._download = (future, clip, motion)
                    else:
                        future, pending, _ = self._download
                        if pending.robot == clip.robot:
                            self._download = (future, clip, motion)
                    return
                self.scene_cache[clip.robot] = RobotScene(clip.robot, path)
            new_motion = motion or self.dataset.load(clip)
            self.scene = self.scene_cache[clip.robot]
            self.motion = new_motion
            self.position = 0.0
            self.scene.pose(self.motion, 0, self.in_place.get())
            self.scene.center()
            self._last_tick = time.perf_counter()
            self.name_label.configure(text=clip.name)
            self.meta_label.configure(text=f"{clip.robot.upper()}  /  {clip.group}    ·    {new_motion.frames} frames"
                                      f"    ·    {new_motion.fps:g} FPS    ·    {new_motion.duration:.2f} s"
                                      f"    ·    {new_motion.joints.shape[1]} DOFs")
            self.timeline.configure(to=max(0, self.motion.frames - 1))
            for item in self.joint_tree.get_children():
                self.joint_tree.delete(item)
            for i, name in enumerate(self.scene.joint_names):
                self.joint_tree.insert("", "end", iid=str(i), text=name.removesuffix("_joint"), values=("0.000",))
            self.status.set(f"{self.dataset.path.name}  ·  Model: {self.scene.path}")
            self.highlight_current()
            print(f"Loaded {clip.key} ({new_motion.frames} frames @ {new_motion.fps:g} FPS)", flush=True)
        except Exception as exc:
            self.report_error(exc)

    def report_error(self, exc):
        from tkinter import messagebox
        self.playing = False
        self.play_button.configure(text="Play")
        self.status.set(str(exc))
        print(f"PHUMA error: {exc}", file=sys.stderr, flush=True)
        messagebox.showerror("PHUMA player", str(exc), parent=self.root)

    def adjacent(self, delta):
        if not self.filtered:
            return
        try:
            index = self.filtered.index(self.motion.clip) if self.motion else 0
        except ValueError:
            index = -1 if delta > 0 else 0
        index = (index + delta) % len(self.filtered)
        self.page = index // self.PAGE_SIZE
        self.fill_page()
        self.load_clip(self.filtered[index])

    def random_clip(self):
        if self.filtered:
            index = random.randrange(len(self.filtered))
            self.page = index // self.PAGE_SIZE
            self.fill_page()
            self.load_clip(self.filtered[index])

    def open_file(self):
        from tkinter import filedialog
        path = filedialog.askopenfilename(parent=self.root, title="Open a trusted PHUMA .npy motion",
                                          filetypes=[("PHUMA motion", "*.npy")])
        if not path:
            return
        try:
            clip = Clip(path, self.robot.get(), "external", Path(path).stem)
            motion = load_motion(path, clip)
            self.load_clip(clip, motion)
        except Exception as exc:
            self.report_error(exc)

    def toggle(self):
        self.playing = not self.playing
        if self.playing and self.motion and self.position >= self.motion.frames - 1:
            self.position = 0.0
        self.play_button.configure(text="Pause" if self.playing else "Play")
        self._last_tick = time.perf_counter()

    def seek(self, value):
        if not self._updating_scale and self.motion:
            self.position = max(0, min(self.motion.frames - 1, float(value)))
            self._last_tick = time.perf_counter()

    def step(self, delta):
        if self.motion:
            self.playing = False
            self.play_button.configure(text="Play")
            self.position = float(max(0, min(self.motion.frames - 1, int(self.position) + delta)))

    def restart(self):
        self.position = 0.0
        self._last_tick = time.perf_counter()

    def reset_camera(self):
        if self.scene:
            self.scene.center()
            self.scene.camera.azimuth = 135
            self.scene.camera.elevation = -18
            self.scene.camera.distance = 3.0 if self.scene.robot == "g1" else 3.8

    def drag_start(self, event):
        self.canvas.focus_set()
        self._drag = (event.x, event.y, event.num)

    def drag_move(self, event):
        if not self.scene or not self._drag:
            return
        x, y, button = self._drag
        dx, dy = event.x - x, event.y - y
        self._drag = (event.x, event.y, button)
        cam = self.scene.camera
        if button != 1 or event.state & 1:
            self.follow.set(False)
            angle = math.radians(cam.azimuth)
            right = np.array([-math.sin(angle), math.cos(angle), 0.0])
            cam.lookat[:] += (-right * dx + np.array([0.0, 0.0, dy])) * cam.distance * 0.0015
        else:
            cam.azimuth -= dx * 0.35
            cam.elevation = max(-89, min(89, cam.elevation - dy * 0.3))

    def zoom(self, direction):
        if self.scene:
            cam = self.scene.camera
            cam.distance = max(0.3, min(40.0, cam.distance * math.exp(direction * 0.1)))

    def screenshot(self):
        if not self.scene or not self.motion:
            return
        from tkinter import filedialog
        path = filedialog.asksaveasfilename(parent=self.root, title="Save screenshot", defaultextension=".png",
                                            initialfile=f"{self.motion.clip.name}_{int(self.position):04d}.png",
                                            filetypes=[("PNG image", "*.png")])
        if path:
            try:
                pixels = self.scene.draw(1280, 960, self.motion, int(self.position), self.trail.get(), self.in_place.get())
                self.Image.fromarray(pixels).save(path)
                self.status.set(f"Screenshot saved: {path}")
            except Exception as exc:
                self.report_error(exc)

    def tick(self):
        if self._closed:
            return
        started = now = time.perf_counter()
        delta = now - self._last_tick
        self._last_tick = now
        if self._download:
            future, clip, motion = self._download
            if future.done():
                self._download = None
                try:
                    future.result()
                    self.load_clip(clip, motion)
                except Exception as exc:
                    self.report_error(exc)
        if self.motion and self.scene:
            if self.playing:
                self.position += delta * self.motion.fps * float(self.speed.get())
                if self.position >= self.motion.frames:
                    if self.auto_next.get() and self.filtered:
                        self.adjacent(1)
                    elif self.loop.get():
                        self.position %= self.motion.frames
                    else:
                        self.position = float(self.motion.frames - 1)
                        self.playing = False
                        self.play_button.configure(text="Play")
            frame = min(int(self.position), self.motion.frames - 1)
            self.scene.pose(self.motion, frame, self.in_place.get())
            if self.follow.get():
                self.scene.center()
            width, height = self.canvas.winfo_width(), self.canvas.winfo_height()
            if width > 10 and height > 10:
                # Keep the renderer size bounded; scale the RGB image to fit the viewport.
                ratio = min(1.0, 1280 / width, 960 / height)
                pixels = self.scene.draw(int(width * ratio), int(height * ratio), self.motion,
                                         frame, self.trail.get(), self.in_place.get())
                picture = self.Image.fromarray(pixels)
                if picture.size != (width, height):
                    picture = picture.resize((width, height), self.Image.Resampling.BILINEAR)
                self._photo = self.ImageTk.PhotoImage(picture)
                self.canvas.itemconfigure(self.image_item, image=self._photo)
            self._updating_scale = True
            self.timeline.set(frame)
            self._updating_scale = False
            root = self.motion.root[frame]
            self.frame_label.configure(text=f"Frame {frame + 1} / {self.motion.frames}    ·    "
                                       f"{frame / self.motion.fps:.2f} / {self.motion.duration:.2f} s    ·    "
                                       f"Root ({root[0]:.2f}, {root[1]:.2f}, {root[2]:.2f}) m")
            if now - self._last_info > 0.1:
                for i, value in enumerate(self.motion.joints[frame]):
                    self.joint_tree.item(str(i), values=(f"{value:+.3f}",))
                self._last_info = now
        elapsed = time.perf_counter() - started
        self.root.after(max(1, int((1 / 30 - elapsed) * 1000)), self.tick)

    def close(self):
        if self._closed:
            return
        self._closed = True
        for scene in self.scene_cache.values():
            scene.close()
        self._download_pool.shutdown(wait=False, cancel_futures=True)
        self.root.destroy()

    def run(self):
        self.root.mainloop()


def choose_clip(dataset, args):
    matches = dataset.filter(args.robot, text=args.search)
    if args.clip:
        exact = next((c for c in dataset.by_robot[args.robot]
                      if c.key == args.clip or c.name == args.clip), None)
        matches = [exact] if exact else dataset.filter(args.robot, text=args.clip)
    if not matches:
        raise ValueError("No motions match the specified robot and search")
    return matches[0]


def export_motion(dataset, args):
    from PIL import Image
    clip = choose_clip(dataset, args)
    motion = dataset.load(clip)
    scene = RobotScene(clip.robot, resolve_model(clip.robot, args.model))
    output = Path(args.snapshot or args.export).expanduser().resolve()
    if output.exists():
        raise ValueError(f"Output already exists; choose another path: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    encoder = None
    try:
        if args.export:
            executable = shutil.which("ffmpeg")
            if not executable:
                raise ValueError("Video export requires an existing ffmpeg executable")
            encoder = subprocess.Popen([
                executable, "-hide_banner", "-loglevel", "error", "-n", "-f", "rawvideo",
                "-vcodec", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{args.width}x{args.height}",
                "-r", str(motion.fps), "-i", "-", "-an", "-c:v", "libx264", "-preset", "fast",
                "-crf", "20", "-pix_fmt", "yuv420p", str(output),
            ], stdin=subprocess.PIPE)
        frames = [min(args.frame, motion.frames - 1)] if args.snapshot else range(motion.frames)
        for frame in frames:
            scene.pose(motion, frame)
            scene.center()
            pixels = scene.draw(args.width, args.height, motion, frame, trail=True)
            if encoder:
                encoder.stdin.write(pixels.tobytes())
            else:
                Image.fromarray(pixels).save(output)
        if encoder:
            encoder.stdin.close()
            if encoder.wait():
                raise RuntimeError("ffmpeg failed to encode the motion")
        print(f"Saved {output} · {clip.key} · {motion.frames} frames @ {motion.fps:g} FPS")
    finally:
        scene.close()
        if encoder and encoder.poll() is None:
            if encoder.stdin and not encoder.stdin.closed:
                encoder.stdin.close()
            encoder.terminate()
            encoder.wait()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, default=PHUMA_ZIP, help="Dataset ZIP or extracted data directory")
    parser.add_argument("--robot", choices=JOINTS, default="g1")
    parser.add_argument("--clip", help="Exact archive path, motion name, or search text")
    parser.add_argument("--search", default="", help="Initial motion filter; words are combined with AND")
    parser.add_argument("--model", type=Path, help="Override the selected robot's MJCF (robot XML, not scene XML)")
    parser.add_argument("--paused", action="store_true", help="Start paused")
    parser.add_argument("--list", action="store_true", help="Print dataset statistics and matching motion names")
    parser.add_argument("--limit", type=int, default=20, help="Maximum number of motion names for --list")
    parser.add_argument("--prepare-models", action="store_true", help="Resolve models for both robots and exit")
    output = parser.add_mutually_exclusive_group()
    output.add_argument("--snapshot", type=Path, help="Render one frame to PNG without opening the player")
    output.add_argument("--export", type=Path, help="Export one clip to MP4 using existing ffmpeg")
    parser.add_argument("--frame", type=int, default=0, help="Zero-based frame for --snapshot")
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--smoke-test-seconds", type=float, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if not 64 <= args.width <= 1600 or not 64 <= args.height <= 1200:
        parser.error("Render size must be 64–1600 pixels wide and 64–1200 pixels high")
    if args.frame < 0 or args.limit < 0:
        parser.error("--frame and --limit must be nonnegative")
    if args.export and (args.width % 2 or args.height % 2):
        parser.error("MP4 width and height must be even")
    if args.prepare_models:
        for robot in JOINTS:
            path = resolve_model(robot)
            scene = RobotScene(robot, path)
            print(f"{robot}: {path} ({len(scene.joint_names)} mapped joints)")
            scene.close()
        return
    dataset = Dataset(args.data)
    try:
        if args.list:
            print(f"Dataset: {dataset.path}\nTotal: {len(dataset.clips):,} clips")
            for robot, clips in dataset.by_robot.items():
                print(f"{robot}: {len(clips):,} clips · collections: {dict(Counter(c.group for c in clips))}")
            matches = dataset.filter(args.robot, text=args.search)
            print(f"Matches: {len(matches):,}")
            for clip in matches[:args.limit]:
                print(clip.key)
        elif args.snapshot or args.export:
            export_motion(dataset, args)
        else:
            Player(dataset, args).run()
    finally:
        dataset.close()


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, RuntimeError) as error:
        print(f"PHUMA: {error}", file=sys.stderr)
        sys.exit(1)
