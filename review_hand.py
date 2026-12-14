"""Dex3-1 tactile view using the local G1 hand meshes and joint transforms."""
import os
from pathlib import Path
import tkinter as tk
from tkinter import ttk
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np
from PIL import Image, ImageTk
from scipy.spatial.transform import Rotation

import review_theme as ui
from player import close_renderer, local_model
from review_tactile import POINTS, SHIFTED, part_name


SIDES = ("left", "right")
JOINTS = ("thumb_0", "thumb_1", "thumb_2", "middle_0", "middle_1", "index_0", "index_1")
COLORS = np.array([[39, 97, 179], [0, 209, 238], [57, 233, 162],
                   [255, 225, 69], [255, 126, 49], [255, 47, 71]])


def palette(values, limit):
    f = np.sqrt(np.clip(np.nan_to_num(values)/limit, 0, 1))
    rgb = np.stack([np.interp(f, np.linspace(0, 1, len(COLORS)), col)
                    for col in COLORS.T], axis=-1).astype(np.uint8)
    rgb[~np.isfinite(values)] = [119, 134, 155]
    return rgb


def model_path():
    override = os.environ.get("PHUMA_DEX3_MODEL")
    if override:
        return Path(override).expanduser().resolve()
    g1 = local_model("g1")
    if g1:
        path = g1.with_name("g1_29dof_with_hand.xml")
        if path.is_file():
            return path.resolve()
    raise FileNotFoundError("找不到带手的 G1 模型。请用 PHUMA_DEX3_MODEL 指定 g1_29dof_with_hand.xml")


def location(hand, packet, slot):
    """Approximate centres on the STL pads in their local link frames, in mm."""
    sign = 1 if hand == 0 else -1
    if packet >= 6:
        z = (7-packet)*26*sign + (6 if slot in (9, 11) else -6)*sign
        return "palm", (117 if slot in (2, 11) else 129, -20.5*sign, z)
    tip = packet % 2
    finger = ("thumb", "middle", "index")[packet//2]
    if tip:
        along = 52 if slot == 3 else 35
        normal = 9.6
        across = {3: 0, 6: 5.5, 8: -5.5}[slot]*sign
    else:
        along = 33 if slot in (0, 2) else 45
        normal = 20
        across = (5.8 if slot in (2, 11) else -5.8)*sign
    if finger == "thumb":
        return f"thumb_{1+tip}", (normal, -along*sign, -across)
    return f"{finger}_{tip}", (along, -normal*sign, across)


def hand_model(path):
    """Isolate just the 16 visual meshes. Keep the MJCF's original link hierarchy."""
    source = ET.parse(path).getroot()
    meshdir = path.parent / source.find("compiler").get("meshdir", "")
    root = ET.fromstring("""<mujoco>
      <compiler angle="radian" autolimits="true"/>
      <visual>
        <global offwidth="1024" offheight="440"/>
        <quality offsamples="4"/>
        <headlight ambient=".36 .38 .42" diffuse=".5 .51 .52" specular=".22 .22 .22"/>
      </visual>
      <asset/>
      <worldbody>
        <light pos="-.4 -.6 .7" dir=".5 .8 -.7" directional="true"
               diffuse=".48 .5 .52" specular=".38 .38 .4" castshadow="false"/>
      </worldbody></mujoco>""")
    for mesh in source.findall("asset/mesh"):
        if "_hand_" in mesh.get("name", ""):
            mesh.set("file", str(meshdir / mesh.get("file")))
            root.find("asset").append(mesh)
    for side in SIDES:
        palm = source.find(f".//body[@name='{side}_wrist_yaw_link']")
        if palm is None:
            raise ValueError(f"缺少 {side} 腕部模型")
        palm.attrib.clear()
        palm.set("name", f"{side}_hand_palm_link")
        for item in list(palm):
            if item.tag in ("joint", "inertial"):
                palm.remove(item)
        for body in palm.iter("body"):
            for item in list(body):
                if item.tag == "joint":
                    item.attrib.pop("class", None)
                if item.tag == "geom":
                    if item.get("group") != "1" or "_hand_" not in item.get("mesh", ""):
                        body.remove(item)
                    else:
                        item.set("rgba", ".38 .45 .54 1" if "palm" in item.get("mesh") else ".53 .59 .68 1")
        root.find("worldbody").append(palm)
    for i, point in enumerate(POINTS):
        link, offset = location(*point)
        body = root.find(f".//body[@name='{SIDES[point[0]]}_hand_{link}_link']")
        if body is None:
            raise ValueError(f"缺少 Dex3-1 指节 {link}")
        ET.SubElement(body, "site", name=f"pt{i}", pos=" ".join(str(x/1000) for x in offset),
                      size=".0046", group="3")
    return mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))


class Hands:
    width, height = 1024, 440
    scale = 1630

    def __init__(self):
        self.model = m = hand_model(model_path())
        self.data = mj.MjData(m)
        self.joints = [m.joint(f"{s}_hand_{name}_joint").qposadr[0] for s in SIDES for name in JOINTS]
        self.sites = [m.site(f"pt{i}").id for i in range(66)]
        self.view = mj.MjvOption()
        self.view.sitegroup[:] = 0
        self.renderer = mj.Renderer(m, width=self.width, height=self.height)
        self.cached = None

    def draw(self, angles, yaw, pitch):
        key = (tuple(angles), yaw, pitch)
        if self.cached is not None and key == self.cached[0]:
            return self.cached[1:]
        for hand, side in enumerate(SIDES):
            sign = 1 if not hand else -1
            rot = (Rotation.from_euler("xyz", [pitch, 0, -yaw*sign], degrees=True)
                   * Rotation.from_euler("xy", [180*hand, -90], degrees=True))
            body = self.model.body(f"{side}_hand_palm_link")
            body.quat[:] = rot.as_quat()[[3, 0, 1, 2]]
            body.pos[:] = [-sign*.157, 0, 0] - rot.apply([.15, -.024*sign, 0])
        self.data.qpos[self.joints] = angles
        mj.mj_forward(self.model, self.data)
        self.renderer.update_scene(self.data, scene_option=self.view)
        scene = self.renderer.scene
        xyz = self.data.site_xpos[self.sites]
        # Keep projected points inside both halves even with a fully bent thumb.
        scale = min(self.scale, (self.height/2-22)/max(.001, abs(xyz[:,2]).max()),
                    (self.width/2-22)/max(.001, abs(xyz[:,0]).max()))
        for cam in scene.camera:
            cam.orthographic = 1
            cam.pos[:] = [0, -1, 0]
            cam.forward[:] = [0, 1, 0]
            cam.up[:] = [0, 0, 1]
            cam.frustum_top = self.height / (2*scale)
            cam.frustum_bottom = -cam.frustum_top
            cam.frustum_center = 0
            cam.frustum_near, cam.frustum_far = .1, 3.
        pixels = self.renderer.render()
        pixels[~pixels.any(axis=2)] = [7, 14, 27]
        points = xyz[:, [0, 2]] * [scale, -scale] + [self.width/2, self.height/2]
        self.cached = key, pixels, points
        return pixels, points

    def close(self):
        close_renderer(self.renderer)


OPEN_HANDS = np.array([1., -.22, 0, 0, 0, 0, 0, 1., .22, 0, 0, 0, 0, 0])


def hex_color(rgb):
    return "#%02x%02x%02x" % tuple(rgb)


def heat_image(pixels, points, values, limit):
    """Overlay local heat spots without estimating pressure at absent sensors."""
    from PIL import ImageDraw
    colors = palette(values, limit)
    output = pixels.copy()
    y, x = np.mgrid[-29:30, -29:30]
    kernel = np.exp(-(x*x+y*y)/290.)[..., None]
    active = np.flatnonzero(values > .02*limit)
    for j in active[np.argsort(values[active])]:
        x, y = np.rint(points[j]).astype(int)
        l, t = max(0, x-29), max(0, y-29)
        patch = output[t:y+30, l:x+30]
        weight = kernel[t-y+29:, l-x+29:][:patch.shape[0], :patch.shape[1]]
        alpha = weight * min(1., (values[j]/limit)**.33)
        patch[:] = patch * (1-alpha) + colors[j]*alpha
    image = Image.fromarray(output)
    brush = ImageDraw.Draw(image)
    for j in np.argsort(np.nan_to_num(values, nan=-1)):
        x, y = np.rint(points[j]).astype(int)
        if not np.isfinite(values[j]):
            brush.ellipse((x-4,y-4,x+4,y+4), fill="#3b4659", outline="#adb6c2")
        else:
            r = 7 if values[j] > .05*limit else 6
            brush.ellipse((x-r,y-r,x+r,y+r), fill=hex_color(colors[j]),
                          outline="#ffffff" if r == 7 else "#a5dcff")
    return image


class TactileWindow:
    def __init__(self, player):
        self.player = player
        self.model = Hands()
        self.win = win = tk.Toplevel(player.root)
        win.title("Dex3-1  ·  双手触觉热力图")
        win.protocol("WM_DELETE_WINDOW", self.close)
        # Keep the pressure map next to the main preview when the desktop fits.
        root = player.root
        x = root.winfo_rootx()+root.winfo_width()+24
        room = root.winfo_screenwidth()-x-20
        if root.winfo_ismapped() and room >= 900:
            win.geometry(f"{min(1040,room)}x756+{x}+{max(0,root.winfo_rooty()-36)}")
        else:
            win.geometry("1040x756")
        win.minsize(800, 630)
        self.drag = self.pointer = None
        self.yaw, self.pitch = 29, -12
        self.live = tk.BooleanVar(value=False)
        top = ui.heading(win, "Dex3-1   双手触觉")
        self.counter = ttk.Label(top, style="Readout.TLabel")
        self.counter.pack(side="left", padx=15)
        ttk.Button(top, text="重置视角", command=self.reset).pack(side="right")
        ttk.Checkbutton(top, text="跟随实测手势", variable=self.live,
                        command=self.reset).pack(side="right", padx=12)
        self.legend = tk.Canvas(win, height=38, highlightthickness=0, bg=ui.PANEL)
        self.legend.pack(fill="x")
        self.stage = tk.Canvas(win, height=1, highlightthickness=0, bg=ui.INPUT)
        self.stage.pack(fill="both", expand=True)
        self.stage.bind("<Configure>", lambda e: self.draw())
        self.stage.bind("<Motion>", self.hover)
        self.stage.bind("<Leave>", lambda e: self.hover(None))
        self.stage.bind("<ButtonPress-1>", self.start_drag)
        self.stage.bind("<B1-Motion>", self.rotate)
        self.detail = ttk.Label(win, padding=(14, 5), foreground=ui.CYAN)
        self.detail.pack(fill="x")
        self.track = tk.Canvas(win, height=68, highlightthickness=0, bg=ui.INPUT)
        self.track.pack(fill="x")
        self.track.bind("<Button-1>", self.seek)
        self.track.bind("<B1-Motion>", self.seek)
        self.track.bind("<Configure>", lambda e: self.chart())
        bottom = ttk.Frame(win, padding=(10, 8))
        bottom.pack(fill="x")
        self.play = player.button(bottom, "播放", self.toggle, "Primary.TButton")
        player.button(bottom, "上一帧", lambda: player.step(-1))
        player.button(bottom, "下一帧", lambda: player.step(1))
        player.button(bottom, "定位峰值", lambda: self.jump(self.data.peak_frame))
        self.hint = ttk.Label(bottom, style="Muted.TLabel")
        self.hint.pack(side="right")
        self.bind_record()
        win.after(180, win.lift)

    def bind_record(self):
        self.data = self.player.record.tactile
        self.pointer = None
        self.win.title(f"Dex3-1  ·  双手触觉热力图  /  {self.player.record.path.stem}")
        self.hint.configure(text=("位置按偏移推定  ·  " if self.data.sources is SHIFTED else "布点示意  ·  ")
                            + "拖动旋转，悬停查看单点")
        self.chart()

    def reset(self):
        self.yaw, self.pitch = (38, -32) if self.live.get() else (29, -12)
        self.draw()

    def start_drag(self, event):
        self.drag = (event.x, event.y, self.yaw, self.pitch)

    def rotate(self, event):
        if self.drag:
            x, y, yaw, pitch = self.drag
            self.yaw = yaw + (event.x-x)*.5
            self.pitch = np.clip(pitch + (event.y-y)*.45, -85, 85)
            self.pointer = None
            self.draw()

    def toggle(self):
        self.player.toggle()
        self.sync_play()

    def sync_play(self):
        self.play.configure(text="暂停" if self.player.playing else "播放")

    def jump(self, frame):
        self.player.pause()
        self.player.seek(frame)

    def seek(self, event):
        self.jump(round((event.x-62)/max(1, self.track.winfo_width()-80)*(len(self.data.peaks)-1)))

    def chart(self):
        data, c = self.data, self.track
        w = c.winfo_width()
        c.delete("all")
        if w < 100:
            return
        x = np.linspace(62, w-18, len(data.peaks))
        for side, label, color in ((0, "左手", ui.CYAN), (1, "右手", "#ffa865")):
            base = 29 + 32*side
            c.create_text(30, base-11, text=label, fill=color)
            c.create_line(62, base, w-18, base, fill=ui.LINE)
            values = data.peaks[:, side]
            y = base-24*np.sqrt(np.clip(values/data.limit, 0, 1))
            # Break the curve at missing frames.
            edges = np.diff(np.r_[0, np.isfinite(y), 0])
            for a, b in zip(np.flatnonzero(edges==1), np.flatnonzero(edges==-1)):
                if b-a > 1:
                    c.create_line(*np.column_stack((x[a:b],y[a:b])).ravel(), fill=color, width=1.5)
                else:
                    c.create_line(x[a],base,x[a],y[a],fill=color)
        self.cursor = c.create_line(0, 0, 0, 68, fill=ui.LIME, width=2)
        self.move_cursor()
        bar = self.legend
        bar.delete("all")
        bar.create_text(16,18,anchor="w",text="压力增量  Δ   ·   原始计数",fill=ui.TEXT)
        left, right = 210, min(w-250, 665)
        for i, rgb in enumerate(palette(np.linspace(0, 1, 150)**2, 1)):
            bar.create_rectangle(left+i*(right-left)/150, 4, left+(i+1)*(right-left)/150, 13,
                                 fill=hex_color(rgb), outline="")
        for f in (0, .25, .5, .75, 1):
            bar.create_text(left+f*(right-left), 25, text=f"{f*f*data.limit:,.0f}",
                            font=(ui.MONO, 9), fill=ui.MUTED)
        bar.create_text(w-16,18,anchor="e",text="●  灰色缺测    ·    双手共用色标",fill=ui.MUTED)

    def move_cursor(self):
        if hasattr(self, "cursor"):
            x = 62 + (self.track.winfo_width()-80)*self.player.frame/max(1, len(self.data.peaks)-1)
            self.track.coords(self.cursor, x, 0, x, 68)

    def hover(self, event):
        self.pointer = (event.x, event.y) if event else None
        self.describe()

    def describe(self):
        frame, data = self.player.frame, self.data
        delta = data.delta[frame]
        j = None
        self.stage.delete("focus")
        if self.pointer and hasattr(self, "points"):
            dist = np.linalg.norm(self.points-self.pointer, axis=1)
            if np.min(dist) < 14:
                j = int(np.argmin(dist))
                x,y = self.points[j]
                self.stage.create_oval(x-10,y-10,x+10,y+10,outline="white",width=2,tags="focus")
        prefix = "测点"
        if j is None:
            if not np.isfinite(delta).any():
                self.detail.configure(text="本帧缺少有效读数")
                return
            j = int(np.nanargmax(delta))
            prefix = "本帧最高"
        hand, packet, slot = POINTS[j]
        side = ("左手","右手")[hand]
        text = f"{prefix}   {side}  {part_name(hand, packet)}   ·   阵列 {packet}  点 {slot}"
        source = data.sources[j]
        if source is None:
            text += "    ·    未采到该测点"
        else:
            text += f"    ·    ID {source[0]} [{source[1]}]"
            value = data.raw[frame,j]
            if np.isfinite(value):
                text += f"    原值 {value:,.0f}"
            if np.isfinite(delta[j]):
                text += f"    基线 {data.baseline[j]:,.0f}    Δ {delta[j]:,.0f}"
            else:
                text += "    缺测"
        self.detail.configure(text=text)

    def regions(self, side, values, scale, x0, y0):
        """Leader lines for the expanded view. Bent or rotated hands can self-occlude."""
        c = self.stage
        base = 33*side
        for name, start, end, x, y in (
                ("食指",14,21, 50,116), ("中指",7,14, 462,116),
                ("拇指",0,7, 50,347), ("掌心",21,33, 462,270)):
            section = values[base+start:base+end]
            value = np.fmax.reduce(section)
            color = ui.MUTED
            if np.isfinite(value) and value > .05*self.data.limit:
                color = hex_color(palette([value], self.data.limit)[0])
            sign = (1 if x < 256 else -1) * (1 if not side else -1)
            x = x0+scale*(1024-x if side else x)
            y = y0+scale*y
            # Approach the nearest edge of a finger or palm from outside the hand.
            group = self.points[base+start:base+end]
            px, py = group[np.argmin(np.linalg.norm(group-[x,y], axis=1))]
            c.create_line(x+sign*32,y,px-sign*26,y,px-sign*11,py,fill=ui.LINE,width=1.5)
            c.create_text(x,y-11,text=name,fill=ui.TEXT,font=(ui.FONT,10))
            c.create_text(x,y+10,text=f"+{value:,.0f}" if np.isfinite(value) else "—",
                          fill=color,font=(ui.MONO,10,"bold"))

    def draw(self):
        c, frame = self.stage, self.player.frame
        w, h = c.winfo_width(), c.winfo_height()
        if min(w,h) < 40:
            return
        angles = self.data.hands[frame]
        live = self.live.get() and np.isfinite(angles).all()
        mode = "实测手势" if live else ("关节缺失 · 展开" if self.live.get() else "展开示意")
        self.counter.configure(text=f"{frame+1:,} / {len(self.data.raw):,}   {frame/self.player.record.fps:.2f} s")
        pixels, points = self.model.draw(angles if live else OPEN_HANDS, self.yaw, self.pitch)
        values = self.data.delta[frame]
        image = heat_image(pixels, points, values, self.data.limit)
        scale = min(w/image.width, (h-36)/image.height)
        size = (max(1,round(image.width*scale)), max(1,round(image.height*scale)))
        if image.size != size:
            image = image.resize(size, Image.Resampling.BILINEAR)
        self.photo = ImageTk.PhotoImage(image)
        c.delete("all")
        x0,y0 = (w-size[0])/2, (h+36-size[1])/2
        c.create_image(x0,y0,anchor="nw",image=self.photo)
        self.points = points*scale + [x0,y0]
        c.create_line(w/2, 42, w/2, h-9, fill=ui.HOVER)
        c.create_text(w/2,20,text=mode,fill=ui.MUTED)
        for side, name in enumerate(("左手", "右手")):
            offset = 33*side
            hand = values[offset:offset+33]
            good = np.isfinite(hand).sum()
            peak = f"Δ {np.nanmax(hand):,.0f}" if good else "—"
            c.create_text(w*(side+.5)/2,20,text=f"{name}    {good}/33   ·   {peak}",
                          fill=ui.CYAN if not side else "#ffa865",font=(ui.FONT,12,"bold"))
            if not live and (self.yaw, self.pitch) == (29, -12):
                self.regions(side, values, scale, x0, y0)
        self.move_cursor()
        self.sync_play()
        self.describe()

    def close(self):
        self.player.touch = None
        self.model.close()
        self.win.destroy()
