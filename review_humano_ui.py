"""HUMANO controls embedded in the review player's library and playback area."""
import sqlite3
import tkinter as tk
from tkinter import ttk, messagebox

import numpy as np
from PIL import Image, ImageTk

import review_theme as ui
from review_humano import ACTION_HAND, GRADES, JOINT_NAMES, SUITES, HumanoEpisode, Library
from viewer_paths import HUMANO, ROOT


CHANNELS = {
    "关节角": ("observation.state", [s.removesuffix("_joint") for s in JOINT_NAMES]),
    "SONIC": ("action.motion_token", [f"token {i:02d}" for i in range(64)]),
    "左手目标": ("teleop.left_hand_joints", ACTION_HAND),
    "右手目标": ("teleop.right_hand_joints", ACTION_HAND),
}
ALL = "全部"


class HumanoPanel:
    def __init__(self, app, left, stage):
        self.app = app
        self.library = Library(HUMANO, ROOT / "统一分类" / "HUMANO.sqlite")
        self.pages = []
        self.filters = ttk.Frame(left, padding=(12, 3))
        self.filters.columnconfigure(1, weight=1)
        self.suite = self.selector(0, "套件", self.suite_changed)
        self.task = self.selector(1, "任务", app.change_view)
        self.grade = self.selector(2, "审核", app.change_view)
        self.grade.configure(values=(ALL, *GRADES))
        self.summary = ttk.Label(self.filters, style="Muted.TLabel")
        self.summary.grid(row=3, columnspan=2, sticky="w", pady=(8, 3))
        self.current_task = ttk.Label(self.filters, foreground=ui.CYAN, wraplength=270)
        self.current_task.grid(row=4, columnspan=2, sticky="w", pady=(0, 3))
        self.filters.bind("<Configure>", lambda e: self.current_task.configure(wraplength=max(120,e.width-28)))
        self.plots = ttk.Frame(stage, padding=(14, 0, 14, 6))
        line = ttk.Frame(self.plots)
        line.pack(fill="x")
        self.group = app.combo(line, list(CHANNELS), self.change_group)
        self.group.configure(width=10)
        self.channel = app.combo(line, CHANNELS["关节角"][1], self.redraw)
        self.channel.configure(width=25)
        self.value = ttk.Label(line, foreground=ui.CYAN)
        self.value.pack(side="right")
        self.plot = tk.Canvas(self.plots, bg=ui.INPUT, height=79, highlightthickness=0)
        self.plot.pack(fill="x", pady=(6, 0))
        self.plot.bind("<Configure>", lambda _: self.redraw())
        self.plot.bind("<Button-1>", self.jump)
        self.plot.bind("<B1-Motion>", self.jump)
        self.trace = None
        self.drag = None
        self.photos = []
        app.canvas.bind("<ButtonPress-1>", self.start_drag)
        app.canvas.bind("<B1-Motion>", self.rotate)
        app.canvas.bind("<Button-4>", lambda e: self.zoom(e, .9))
        app.canvas.bind("<Button-5>", lambda e: self.zoom(e, 1.1))

    def selector(self, row, name, callback):
        ttk.Label(self.filters, text=name, style="Muted.TLabel").grid(row=row, column=0, sticky="w", padx=(0,8))
        box = ttk.Combobox(self.filters, values=(ALL,), state="readonly", width=12)
        box.current(0)
        box.grid(row=row, column=1, sticky="ew", pady=2)
        box.bind("<<ComboboxSelected>>", lambda _: callback())
        return box

    def sync_options(self):
        suites = {t.archive.parent.name for t in self.library.takes.values()}
        self.suites = {f"{v}  /  {k}": k for k,v in SUITES.items() if k in suites}
        self.suite.configure(values=(ALL, *self.suites))
        if self.suite.get() not in self.suites:
            self.suite.current(0)
        suite = self.suites.get(self.suite.get())
        available = [t for t in self.library.takes.values() if not suite or t.archive.parent.name == suite]
        self.tasks = {t.label: t.archive.stem for t in available}
        self.task.configure(values=(ALL, *self.tasks))
        if self.task.get() not in self.tasks:
            self.task.current(0)

    def suite_changed(self):
        self.task.current(0)
        self.sync_options()
        self.app.change_view()

    def reset(self):
        self.suite.current(0)
        self.grade.current(0)
        self.suite_changed()

    def refresh(self, page):
        app = self.app
        app.cancel_scan.clear()
        def scan():
            takes = self.library.scan(app.cancel_scan)
            if takes is None:
                return None
            return takes, self.library.decisions()
        def show(result):
            if result is None:
                app.status.set("已停止读取 HUMANO 目录")
                app.caption.configure(text="已停止扫描")
                app.resize_stage()
                return
            self.library.takes, self.library.marks = result
            self.sync_options()
            self.show_results(page)
        app.job("正在读取 HUMANO 训练示范…", scan, show)

    def show_results(self, page=0):
        app = self.app
        suite = self.suites.get(self.suite.get())
        task = self.tasks.get(self.task.get())
        grade = self.grade.get()
        app.matches, app.library_grades = self.library.search(
            suite, task, None if grade == ALL else grade, app.query.get().casefold().split())
        self.pages = self.library.task_pages(app.matches)
        self.summary.configure(text=f"{len(self.pages)} 个任务   /   {len(app.matches):,} 段示范")
        app.show_page(page)

    def page_items(self, page):
        if not self.pages:
            self.current_task.configure(text="")
            return []
        self.current_task.configure(text=self.page_hint(page))
        return self.pages[page]

    def page_hint(self, page):
        entries = self.pages[page]
        take = self.library.takes[entries[0].key]
        return f"{SUITES[take.archive.parent.name]} / {take.label}   ·   {len(entries)} 段"

    def label(self, entry):
        take = self.library.takes[entry.key]
        initial = {"open": "已打开", "closed": "已关闭"}.get(take.initial, take.initial)
        return f"{take.number}   EP {take.episode:03d}   {take.frames/take.fps:.2f} s   {initial}"

    def annotate(self):
        app = self.app
        if app.busy or not isinstance(app.record, HumanoEpisode):
            return
        app.pause()
        take = app.record.take
        grade, saved, note = self.library.marks.get(take.key, (GRADES[0], None, ""))
        dialog = tk.Toplevel(app.root)
        dialog.title("HUMANO 示范审核")
        dialog.transient(app.root)
        dialog.resizable(False, False)
        box = ttk.Frame(dialog, padding=18)
        box.pack(fill="both", expand=True)
        ttk.Label(box, text=f"{take.number}   {take.label} / EP {take.episode:03d}", style="Heading.TLabel").pack(anchor="w")
        frame = app.frame
        ttk.Label(box, text=f"当前帧 {frame}   /   {frame/take.fps:.2f} s", style="Muted.TLabel").pack(anchor="w")
        choice = tk.StringVar(value=grade)
        row = ttk.Frame(box)
        row.pack(anchor="w",pady=12)
        for value in GRADES:
            ttk.Radiobutton(row, text=value, value=value, variable=choice).pack(side="left",padx=(0,15))
        ttk.Label(box, text="审核备注").pack(anchor="w")
        editor = tk.Text(box, width=46, height=4, bg=ui.INPUT, fg=ui.TEXT,
                         insertbackground=ui.TEXT, font=(ui.FONT,10), wrap="char", padx=8, pady=7)
        editor.pack(fill="x", pady=6)
        editor.insert("1.0", note)
        buttons = ttk.Frame(box)
        buttons.pack(fill="x", pady=(8,0))
        def save():
            try:
                self.library.save(take.key, choice.get(), frame, editor.get("1.0","end-1c").strip())
            except (OSError, sqlite3.Error, ValueError) as exc:
                messagebox.showerror("保存失败", str(exc), parent=dialog)
                return
            dialog.destroy()
            if self.grade.get() not in (ALL, choice.get()) or app.query.get().strip():
                app.change_view()
            else:
                self.show_results(app.page)
                self.mark_label()
                if app.entry in app.items:
                    app.listbox.see(app.items.index(app.entry))
            app.status.set(f"已保存  {take.key}   /   帧 {frame}   /   {choice.get()}")
        if saved is not None:
            def go_back():
                dialog.destroy()
                app.seek(saved)
            ttk.Button(buttons, text=f"定位标记帧 {saved}", command=go_back).pack(side="left")
        ttk.Button(buttons, text="保存", style="Primary.TButton", command=save).pack(side="right")
        ttk.Button(buttons, text="取消", command=dialog.destroy).pack(side="right", padx=7)
        dialog.bind("<Escape>", lambda _: dialog.destroy())
        dialog.grab_set()

    def mark_label(self):
        grade, _, _ = self.library.marks.get(self.app.entry.key, (GRADES[0],None,""))
        self.app.quality.configure(text=f"标注 · {grade}")

    def change_group(self):
        self.channel.configure(values=CHANNELS[self.group.get()][1])
        self.channel.current(0)
        self.redraw()

    def jump(self, event):
        if isinstance(self.app.record, HumanoEpisode):
            self.app.pause()
            self.app.seek(round((event.x-8) / max(1,self.plot.winfo_width()-16) * (self.app.record.frames-1)))

    def start_drag(self, event):
        self.drag = (event.x,event.y) if event.x < self.app.canvas.winfo_width()/2 else None

    def rotate(self, event):
        if self.drag and isinstance(self.app.record, HumanoEpisode):
            cam = self.app.scenes["humano"].camera
            cam.azimuth -= .45*(event.x-self.drag[0])
            cam.elevation = np.clip(cam.elevation+.4*(event.y-self.drag[1]), -89, 89)
            self.drag = (event.x,event.y)
            self.app.draw()

    def zoom(self, event, factor):
        if isinstance(self.app.record, HumanoEpisode) and event.x < self.app.canvas.winfo_width()/2:
            cam = self.app.scenes["humano"].camera
            cam.distance = np.clip(cam.distance*factor,.35,9.)
            self.app.draw()

    def redraw(self):
        self.trace = None
        if isinstance(self.app.record, HumanoEpisode):
            self.draw_trace(self.app.record, self.app.frame)

    def draw_trace(self, record, i):
        field = CHANNELS[self.group.get()][0]
        col = self.channel.current()
        data = record.arrays[field][:,col]
        w, h = max(48,self.plot.winfo_width()), max(32,self.plot.winfo_height())
        key = (record.take.key,field,col,w,h)
        if self.trace != key:
            self.plot.delete("all")
            lo, hi = data.min(), data.max()
            ys = h/2 - (data - (lo+hi)/2) * (h-20) / max(hi-lo,1e-7)
            points = np.column_stack((np.linspace(8,w-8,len(data)),ys))
            self.plot.create_line(8,h/2,w-8,h/2,fill=ui.LINE)
            if len(points)>1:
                self.plot.create_line(*points.ravel().tolist(),fill=ui.CYAN,width=1.5)
            self.trace = key
        x = 8 + (w-16)*i/max(record.frames-1,1)
        self.plot.delete("cursor")
        self.plot.create_line(x,0,x,h,fill=ui.LIME,width=2,tags="cursor")
        unit = "" if field == "action.motion_token" else " rad"
        self.value.configure(text=f"{data[i]:.4f}{unit}")

    def draw(self, rec, i, width, height):
        scene = self.app.scenes["humano"]
        scene.pose(rec.motion, i)
        scene.center()
        scene.camera.lookat[2] = max(.72,scene.data.xpos[scene.pelvis_id,2])
        canvas = self.app.canvas
        half = width//2
        size = min(half-3,1000), min(height,700)
        scene_image = Image.fromarray(scene.draw(*size))
        rgb = rec.video.frame(i)
        scale = min((width-half-3)/rgb.width, height/rgb.height)
        rgb = rgb.resize((int(rgb.width*scale), int(rgb.height*scale)),Image.Resampling.BILINEAR)
        self.photos = [ImageTk.PhotoImage(im) for im in (scene_image,rgb)]
        for x, image, label in zip((0,half), self.photos, ("G1  /  43 关节","第一视角  /  RGB")):
            canvas.create_image(x+half/2,height/2,image=image)
            title = canvas.create_text(x+12,8,text=label,anchor="nw",fill=ui.TEXT,font=(ui.FONT,10,"bold"))
            x0,y0,x1,y1 = canvas.bbox(title)
            canvas.create_rectangle(x0-5,y0-2,x1+5,y1+2,fill=ui.PANEL,outline="")
            canvas.tag_raise(title)
        canvas.create_line(half,0,half,height,fill=ui.LINE)
        self.draw_trace(rec,i)
