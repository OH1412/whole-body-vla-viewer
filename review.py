"""Multi-dataset motion review desktop."""
import argparse
import fcntl
import json
import math
from pathlib import Path
from concurrent.futures import CancelledError, ThreadPoolExecutor
import sqlite3
import hashlib
import subprocess
import sys
import time
from threading import Event
import tkinter as tk
from tkinter import ttk, messagebox, simpledialog
import zipfile

import numpy as np
from PIL import Image, ImageTk
from player import RobotScene, resolve_model
from viewer_paths import CACHE, EVERY, HERE, HUMANO, PHUMA_ZIP, ROOT, SEED, available_sources
from review_humano import SOURCE as HUMANO_NAME, HumanoEpisode, JOINT_NAMES, model_path
from review_humano_ui import HumanoPanel
from review_data import Archive, Entry, Episode, VideoEpisode, NAMES, RobotRecord, Shelves, Skeleton
from review_move import curate
from review_catalog import Catalog, GRADES, PATH_FIELDS, SOURCES, clip_id, episode_key
from review_queue import ReviewQueue
from review_objects import ObjectPanel, position_tracks
from review_hand import TactileWindow
from review_soma import ClayView
from review_interaction import Note, episode_labels, grab_note, prop_name, seed_note, task_notes
from review_pair import VARIANTS, LABELS, PairSource, paired_paths, seed_table
import review_theme as ui

TRASH = "审核回收站"
PAGE_SIZE = 150


def videos(path):
    video_dir = EVERY/"videos"/path.parent.name
    return sorted(video_dir.glob("**/"+path.stem+".mp4"))


class Review:
    def __init__(self, root, library=None, catalog=None, tactile_episode=None, humano=False):
        self.root = root
        self.catalog = catalog or Catalog(ROOT/"统一分类")
        self.queue = self.index_target = self.clay = None
        self.clay_enabled = True
        self.clay_photos = {}
        self.clay_error = ""
        self.shelves = Shelves(library or ROOT/"审核分类")
        self.lock = (self.shelves.root/".review.lock").open("a")
        fcntl.flock(self.lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        self.pool = ThreadPoolExecutor(max_workers=1)
        self.pair_pool = ThreadPoolExecutor(max_workers=3)
        self.pair_stop = Event()
        self.pair_sources = {v:PairSource(SEED,v,CACHE/"bones-index") for v in VARIANTS}
        self.pairs,self.pair_jobs,self.pair_errors = {},{},{}
        self.loading_entry = self.next_entry = None
        self.field_win = None
        self.touch = None
        self.busy = self.playing = self.refresh_pending = False
        self.record = self.entry = self.bundle = self.video = self.video_win = None
        self.depth_win = None
        self.cancel_scan = Event()
        self.shelf_win = None
        self.sources, self.scenes = {}, {}
        self.phuma_archive = self.phuma_stamp = None
        self.episode_labels = {}
        self.items, self.page = [], 0
        self.frame = 0
        root.title("全身动作审核")
        ui.install(root)
        root.geometry("1280x820")
        root.minsize(980,620)
        header = ttk.Frame(root,padding=(20,12))
        header.pack(fill="x")
        mark = tk.Canvas(header,width=39,height=39,bg=ui.HOVER,highlightthickness=0)
        mark.pack(side="left",padx=(0,12))
        mark.create_line(5,23,12,23,16,12,22,29,26,16,33,16,fill=ui.CYAN,width=3)
        ttk.Label(header,text="动作审核台",style="Title.TLabel").pack(side="left",padx=(0,30))
        available = available_sources()
        default = next((n for n, ok in zip(NAMES, available) if ok), NAMES[0])
        if humano or (not any(available) and (HUMANO/"data").is_dir()):
            default = HUMANO_NAME
        self.source = tk.StringVar(value=default)
        self.tabs = {}
        for name in (*NAMES, HUMANO_NAME):
            def switch(n=name):
                self.source.set(n)
                self.change_source()
            self.tabs[name] = self.button(header,name,switch)
        self.folder_button = ttk.Button(header,text="文件夹管理",command=self.shelf)
        self.folder_button.pack(side="right")
        self.review_button = ttk.Button(header,text="统一分类与质量复审",command=self.open_queue,style="Primary.TButton")
        self.review_button.pack(side="right",padx=6)
        pane = tk.PanedWindow(root,orient="horizontal",bg=ui.PAGE,bd=0,sashwidth=10,
                              sashrelief="flat",showhandle=False)
        pane.pack(fill="both",expand=True,padx=16,pady=(14,8))
        left = ui.panel(pane); pane.add(left,minsize=258,width=315,stretch="never")
        heading = ui.heading(left,"动作库")
        ttk.Button(heading,text="重置筛选",width=8,command=self.reset_library_filters).pack(side="right")
        filters = ttk.Frame(left,padding=(12,2))
        self.standard_filters = filters
        filters.pack(fill="x")
        filters.columnconfigure(1,weight=1)
        self.library_filters = {}
        self.library_grades = {}
        for i,(key,label,values) in enumerate((
                ("variant","数据表示",("g1","h1_2")), ("grade","质量等级",("全部",*GRADES)),
                ("major","动作大类",("全部",)), ("family","动作组",("全部",)),
                ("action","动作类型",("全部",)), ("detail","具体动作",("全部",)))):
            ttk.Label(filters,text=label,style="Muted.TLabel").grid(row=i,column=0,sticky="w",padx=(0,8))
            box=ttk.Combobox(filters,values=values,state="readonly",width=12)
            box.grid(row=i,column=1,sticky="ew",pady=1)
            box.current(0)
            if key=="variant":
                self.variant=box
                box.bind("<<ComboboxSelected>>",lambda _:self.change_view())
            else:
                self.library_filters[key]=box
                box.bind("<<ComboboxSelected>>",lambda _,key=key:self.library_filter_changed(key))
        bar = ttk.Frame(left,padding=(12,5)); bar.pack(fill="x")
        self.search_bar = bar
        self.query = ttk.Entry(bar,width=10); self.query.pack(side="left",fill="x",expand=True)
        self.query.bind("<Return>", lambda _: self.change_view())
        self.button(bar,"筛选",self.change_view)
        self.props_only = tk.BooleanVar()
        self.prop_filter = ttk.Checkbutton(left,text="仅有道具标注",variable=self.props_only,command=self.change_view)
        lib = ttk.Frame(left,padding=(10,6)); lib.pack(fill="both",expand=True)
        self.listbox = tk.Listbox(lib,width=18,height=1,exportselection=False,bg=ui.INPUT,fg=ui.TEXT,
                                selectbackground=ui.HOVER,selectforeground=ui.CYAN,
                                highlightthickness=0,bd=0,activestyle="none",font=(ui.FONT,10))
        scroll = ttk.Scrollbar(lib,command=self.listbox.yview)
        scroll.pack(side="right",fill="y")
        horizontal = ttk.Scrollbar(lib,orient="horizontal",command=self.listbox.xview)
        horizontal.pack(side="bottom",fill="x")
        self.listbox.configure(yscrollcommand=scroll.set,xscrollcommand=horizontal.set)
        self.listbox.pack(fill="both",expand=True)
        self.listbox.bind("<<ListboxSelect>>", self.select)
        nav = ttk.Frame(left,padding=5); nav.pack()
        self.button(nav,"‹",lambda:self.turn(-1))
        self.page_label = ttk.Button(nav,width=0,command=self.jump_page); self.page_label.pack(side="left")
        self.button(nav,"›",lambda:self.turn(1))
        self.button(nav,"停止扫描",self.cancel_scan.set)
        stage = ui.panel(pane); pane.add(stage,minsize=490,stretch="always")
        stagebar = ui.heading(stage,"动作预览")
        self.inspect = ttk.Button(stagebar,text="原始记录  ↗",command=self.raw_window)
        self.inspect.pack(side="right")
        self.plot_button = ttk.Button(stagebar,text="字段视图",command=self.field_window)
        self.plot_button.pack(side="right",padx=4)
        self.extras = {}
        for title, fn in [("视频",self.open_video),("深度图",self.open_depth),("触觉热图",self.open_touch),("专用视图",self.classic),
                          ("通道图",self.toggle_channels),("人体表面",self.toggle_clay)]:
            self.extras[title] = ttk.Button(stagebar,text=title,command=fn)
        self.extras["人体表面"].configure(text="显示骨架")
        self.canvas = tk.Canvas(stage,bg=ui.INPUT,highlightthickness=0,height=1,width=1)
        self.canvas.pack(fill="both",expand=True,padx=1)
        self.canvas.bind("<Configure>",lambda _:self.resize_stage())
        details = ttk.Frame(stage,padding=(14,8)); details.pack(fill="x")
        self.readout = ttk.Label(details,text="—",style="Readout.TLabel"); self.readout.pack(side="right")
        self.quality = ttk.Button(details,text="质量复审",command=self.open_queue)
        self.quality.pack(side="right",padx=7)
        self.caption = ttk.Label(details,text="选择动作进行预览",width=1); self.caption.pack(side="left",fill="x",expand=True)
        self.note_panel = ttk.Frame(stage,padding=(14,2,14,5))
        self.note_title = ttk.Label(self.note_panel,foreground=ui.CYAN)
        self.note_title.pack(fill="x")
        self.note_body = ttk.Label(self.note_panel,wraplength=650,justify="left")
        self.note_body.pack(fill="x")
        self.note_panel.bind("<Configure>",lambda ev:self.note_body.configure(wraplength=max(200,ev.width-32)))
        self.note_track = tk.Canvas(self.note_panel,height=12,bg=ui.INPUT,highlightthickness=0)
        self.note_track.bind("<Button-1>",self.jump_interaction)
        self.note_track.bind("<Configure>",lambda _:self.draw_note())
        controls = ttk.Frame(stage,padding=(12,2,12,12)); controls.pack(fill="x")
        self.transport = controls
        self.humano = HumanoPanel(self, left, stage)
        self.objects = ObjectPanel(stage,controls)
        self.last_note = None
        self.play_button = self.button(controls,"▶  播放",self.toggle,"Primary.TButton")
        self.button(controls,"上一帧",lambda:self.step(-1))
        self.button(controls,"下一帧",lambda:self.step(1))
        self.scale = tk.Scale(controls,from_=0,to=1,orient="horizontal",showvalue=0,
                              bg=ui.PANEL,troughcolor=ui.HOVER,activebackground=ui.CYAN,
                              bd=0,highlightthickness=0,sliderrelief="flat",sliderlength=12,width=8)
        self.scale.pack(side="left",fill="x",expand=True)
        self.scale.bind("<ButtonPress-1>",lambda _:self.pause())
        self.scale.bind("<B1-Motion>",lambda _:root.after_idle(self.scrub))
        self.scale.bind("<ButtonRelease-1>",lambda _:root.after_idle(self.scrub))
        self.status = tk.StringVar()
        self.inspect.state(["disabled"])
        self.view_revision = 0
        tk.Label(root,textvariable=self.status,bg=ui.PAGE,fg=ui.MUTED,font=(ui.FONT,9),
                 anchor="w").pack(before=pane,side="bottom",fill="x",padx=17,pady=(0,8))
        root.protocol("WM_DELETE_WINDOW",self.close)
        self.tactile_target = None
        if tactile_episode is not None:
            self.tactile_target = f"episode_{tactile_episode:06d}"
            self.source.set(NAMES[2])
            self.query.insert(0, self.tactile_target)
        self.change_source()
        root.after(40,self.tick)

    def button(self,parent,title,fn,style="TButton"):
        button = ttk.Button(parent,text=title,command=fn,style=style,width=0)
        button.pack(side="left",padx=3,pady=2)
        return button

    def resize_stage(self):
        if self.record:
            if not self.playing:
                self.draw()
        else:
            self.canvas.delete("all")
            self.canvas.create_text(self.canvas.winfo_width()/2,self.canvas.winfo_height()/2,
                                    text=self.caption.cget("text"),fill=ui.MUTED,font=(ui.FONT,13))

    def step(self,amount):
        self.pause()
        self.seek(self.frame+amount)

    def combo(self,parent,values,callback):
        box = ttk.Combobox(parent,values=values,state="readonly",width=18)
        box.current(0); box.pack(side="left")
        box.bind("<<ComboboxSelected>>",lambda _:callback())
        return box

    def job(self, label, work, finished, failed=None, *, view_only=True):
        if self.busy:
            return
        self.busy = True
        self.pause()
        self.status.set(label)
        revision = self.view_revision
        future = self.pool.submit(work)
        def poll():
            if not future.done():
                self.root.after(80,poll)
                return
            self.busy = False
            try:
                if not view_only or (revision == self.view_revision and self.index_target is None):
                    finished(future.result())
                elif not future.exception():
                    stale = future.result()
                    if isinstance(stale, tuple) and stale and isinstance(stale[0], HumanoEpisode):
                        stale[0].close()
            except Exception as exc:
                if not (failed and failed()):
                    self.status.set(str(exc))
                    if view_only and self.entry is None:
                        self.caption.configure(text=f"{self.source.get()} · 读取失败")
                        self.resize_stage()
                    messagebox.showerror("审核",str(exc),parent=self.root)
            if self.index_target is not None and not self.busy:
                row,self.index_target = self.index_target,None
                self.refresh_pending = False
                self.play_indexed(row)
            elif self.refresh_pending and not self.busy:
                self.refresh_pending = False
                self.refresh()
        self.root.after(30,poll)

    def update_library_choices(self, start=0, reset=False):
        source=SOURCES[self.source.get()]
        indexed=self.catalog.index.is_file()
        self.library_filters['grade'].configure(state='readonly' if indexed else 'disabled')
        parents=[]
        for i,key in enumerate(PATH_FIELDS):
            box=self.library_filters[key]
            if i>=start:
                choices=self.catalog.facet_values(key,parents,source) if indexed and '全部' not in parents else ()
                box.configure(values=('全部',*choices),state='readonly' if choices else 'disabled')
                if reset or box.get() not in choices:
                    box.set('全部')
            parents.append(box.get())

    def library_filter_changed(self, key):
        if key in PATH_FIELDS:
            self.update_library_choices(PATH_FIELDS.index(key)+1,reset=True)
        self.change_view()

    def reset_library_filters(self):
        self.query.delete(0,"end")
        if self.source.get() == HUMANO_NAME:
            self.humano.reset()
            return
        self.props_only.set(False)
        self.library_filters['grade'].set('全部')
        self.update_library_choices(reset=True)
        self.change_view()

    def active_library_filters(self):
        return {k:box.get() for k,box in self.library_filters.items() if box.get()!='全部'}

    def catalog_changed(self, new_snapshot=False):
        if self.source.get() == HUMANO_NAME:
            return
        self.show_quality()
        if new_snapshot:
            self.update_library_choices()
        if self.active_library_filters() or new_snapshot:
            self.change_view()
        elif self.items:
            self.show_page(self.page)

    def change_source(self, target=None, start_frame=0):
        name = self.source.get()
        for tab_name,tab in self.tabs.items():
            tab.configure(style="Active.TButton" if tab_name == name else "TButton")
        if getattr(self, "previous_source", name) != name:
            self.query.delete(0,"end")
        self.previous_source = name
        if name == HUMANO_NAME:
            self.standard_filters.pack_forget()
            self.prop_filter.pack_forget()
            self.humano.filters.pack(before=self.search_bar,fill="x")
            self.folder_button.pack_forget()
            self.review_button.configure(text="标注当前示范")
            self.change_view()
            return
        self.humano.filters.pack_forget()
        self.standard_filters.pack(before=self.search_bar,fill="x")
        self.folder_button.pack(before=self.review_button,side="right")
        self.review_button.configure(text="统一分类与质量复审")
        if target:
            self.library_filters['grade'].set('全部')
        self.update_library_choices(reset=bool(target))
        if self.source.get()==NAMES[1]:
            self.prop_filter.pack(before=self.listbox.master,anchor="w",padx=12)
        else:
            self.prop_filter.pack_forget()
        variants = (["g1","h1_2"],["g1","soma_uniform","soma_proportional"],["episode"])
        self.variant.configure(values=variants[NAMES.index(self.source.get())])
        self.variant.current(0)
        if target:
            self.variant.set(target.variant)
        self.change_view(target,start_frame)

    def change_view(self, target=None, start_frame=0):
        self.index_target = None
        self.objects.reset()
        self.quality.configure(text="质量复审")
        self.clay_photos.clear()
        self.view_revision += 1
        self.pause()
        self.humano.plots.pack_forget()
        self.humano.photos.clear()
        if isinstance(self.record, HumanoEpisode):
            self.record.close()
        self.cancel_scan.set()
        self.pair_stop.set()
        self.pairs,self.pair_jobs,self.pair_errors = {},{},{}
        self.loading_entry = self.next_entry = None
        self.entry = self.record = self.bundle = None
        self.media = []
        self.items,self.matches,self.page = [],[],0
        self.humano.pages = []
        self.humano.current_task.configure(text="")
        self.library_grades = {}
        self.listbox.delete(0,"end")
        self.page_label.configure(text="—")
        if self.field_win:
            self.field_win.destroy()
            self.field_win = None
        self.close_video()
        self.close_depth()
        if self.touch:
            self.touch.close()
        self.note_panel.pack_forget()
        self.last_note = None
        for button in self.extras.values():
            button.pack_forget()
        self.inspect.state(["disabled"])
        self.update_shelf_sample()
        self.frame = 0
        self.scale.configure(to=0)
        self.scale.set(0)
        self.readout.configure(text="—")
        self.caption.configure(text=f"正在加载 {self.source.get()}…")
        self.resize_stage()
        if target is None:
            self.refresh()
        else:
            self.items = self.matches = [target]
            self.listbox.insert("end","  "+Path(target.key).stem)
            self.listbox.selection_set(0)
            self.page_label.configure(text="复审记录")
            self.load(target,indexed=True,start_frame=start_frame)

    def open_queue(self):
        if self.source.get() == HUMANO_NAME:
            self.humano.annotate()
            return
        if not self.catalog.index.is_file():
            self.status.set(f"质量复审需要本地分类索引 {self.catalog.index}。可直接浏览和播放动作。")
            return
        if self.queue:
            self.queue.win.lift()
            self.queue.follow()
        else:
            self.queue = ReviewQueue(self,self.catalog)

    def show_quality(self):
        if isinstance(self.record, HumanoEpisode):
            self.humano.mark_label()
            return None
        row = None
        if self.entry and self.catalog.index.exists():
            try:
                row = self.catalog.get(clip_id(self.entry))
            except (OSError, ValueError, sqlite3.Error) as exc:
                self.status.set(str(exc))
        self.quality.configure(text=(("终审 · " if row["updated"] else "初评 · ") if row else "")+
                               (row["grade"] if row else "质量复审"))
        return row

    def play_indexed(self,row):
        if self.busy:
            self.index_target = row
            if self.loading_entry:
                self.cancel_scan.set()
            return
        name = next(k for k,source in SOURCES.items() if source==row["source"])
        if name==NAMES[2]:
            key = Path(row["container"]).relative_to(EVERY.name).as_posix()
            entry = Entry(name,episode_key(key) if (EVERY/episode_key(key)).is_file() else key,"episode")
        else:
            entry = Entry(name,row["member"],row["representation"],-1 if name==NAMES[1] else 0)
        self.source.set(name)
        self.query.delete(0,"end")
        self.change_source(entry,row.get("start_frame",0))

    def archive(self,variant):
        if variant not in self.sources:
            self.sources[variant] = Archive(SEED,variant)
        return self.sources[variant]

    def phuma_zip(self):
        path = PHUMA_ZIP
        stat = path.stat()
        stamp = stat.st_ino,stat.st_size,stat.st_mtime_ns
        if self.phuma_archive is None or self.phuma_stamp != stamp:
            if self.phuma_archive:
                self.phuma_archive.close()
            self.phuma_archive = zipfile.ZipFile(path)
            self.phuma_stamp = stamp
        return self.phuma_archive

    def moved_seed_members(self):
        return {json.loads(p.read_text())["entry"]["key"]
                for p in self.shelves.root.glob("**/BONES-SEED/*/record.json")}

    def local_episodes(self):
        meta=EVERY/"meta"
        episodes,tasks=meta/"episodes.jsonl",meta/"tasks.jsonl"
        self.episode_labels=episode_labels(meta,episodes.stat().st_mtime_ns,tasks.stat().st_mtime_ns) if episodes.is_file() and tasks.is_file() else {}
        local={p.stem:p for p in (EVERY/"data").glob("chunk-*/*.parquet") if p.stat().st_size}
        for p in (EVERY/"videos").glob("chunk-*/egocentric/*.mp4"):
            if p.stem not in local and p.stat().st_size:
                local[p.stem]=p
        return local

    def filtered_library(self, name, variant, filters, words, props_only):
        matches,grades=[],{}
        is_episode=name==NAMES[2]
        if is_episode:
            local=self.local_episodes()
        elif name==NAMES[0]:
            members=self.phuma_zip().NameToInfo
        else:
            moved=self.moved_seed_members()
        with self.catalog.connect() as db:
            rows=self.catalog.rows(db,source=SOURCES[name],representation='' if is_episode else variant,
                                   words=words,props_only=props_only and name==NAMES[1],library_keys=True,**filters)
            for key,grade in rows:
                if self.cancel_scan.is_set():
                    return None
                if is_episode:
                    path=local.get(Path(key).stem)
                    if path is None:
                        continue
                    key=path.relative_to(EVERY).as_posix()
                elif (name==NAMES[0] and key not in members) or (name==NAMES[1] and key in moved):
                    continue
                matches.append(Entry(name,key,variant,-1 if name==NAMES[1] else 0))
                grades[key]=grade
        return matches,grades

    def refresh(self, page=0):
        if self.busy:
            self.cancel_scan.set()
            self.refresh_pending = True
            return
        name, variant = self.source.get(),self.variant.get()
        if name == HUMANO_NAME:
            self.humano.refresh(page)
            return
        if not available_sources()[NAMES.index(name)]:
            self.caption.configure(text=f"未找到 {name} 数据，请检查数据目录")
            self.status.set(f"当前数据目录 {ROOT}    ·    可用 --data-root 指定其他目录")
            self.resize_stage()
            return
        self.cancel_scan.clear()
        query = self.query.get().casefold().split()
        props_only = self.props_only.get()
        filters = self.active_library_filters()
        def scan():
            if filters:
                return self.filtered_library(name,variant,filters,query,props_only)
            def match(key):
                return all(q in key.casefold() for q in query)
            if name == NAMES[1]:
                fields = ["move_"+v+"_path" for v in VARIANTS]
                table = seed_table(next((SEED/"metadata").glob("*v004.parquet")))
                known = [self.pair_sources[v].indexed_members() for v in VARIANTS]
                moved = self.moved_seed_members()
                # Put a few immediately playable members first; the rest of the
                # catalog is searchable before the large gzip seek index is built.
                primary = VARIANTS.index(variant)
                early = {}
                if not known[primary]:
                    arc = self.archive(variant)
                    if not arc.entries and not arc.done:
                        arc.more(8)
                    early = {e.key:e for e in arc.entries}
                first,paired,located,rest = [],[],[],[]
                for *paths,value in zip(*(table[col].to_pylist() for col in fields+["content_props"])):
                    k = paths[primary]
                    prop = prop_name(value)
                    if k and k not in moved and (prop or not props_only) and match(k+" "+prop):
                        entry = early.get(k) or Entry(name,k,variant,-1)
                        if k not in early and k not in known[primary]:
                            rest.append(entry)
                            continue
                        companions = sum(p in known[i] for i,p in enumerate(paths) if i!=primary)
                        (located,paired,first)[companions].append(entry)
                paired.sort(key=lambda e:known[primary].get(e.key,e.offset))
                located.sort(key=lambda e:known[primary].get(e.key,e.offset))
                matches = first+paired+located+rest
            elif name == NAMES[0]:
                matches = [Entry(name,k,variant) for k in sorted(self.phuma_zip().namelist())
                           if k.endswith(".npy") and variant in k.split("/") and match(k)]
                self.more = False
            else:
                local=self.local_episodes()
                matches = [Entry(name,p.relative_to(EVERY).as_posix(),variant)
                           for p in sorted(local.values(), key=lambda p:p.stem)
                           if match(str(p)+" "+self.episode_labels.get(p.stem,"").replace("_"," ")+" "+self.episode_labels.get(p.stem,""))]
                self.more = False
            return matches,{}
        def show(result):
            if result is None:
                self.status.set("已停止筛选")
                self.caption.configure(text="已停止筛选")
                self.resize_stage()
                return
            self.matches,self.library_grades = result
            self.show_page(page)
        self.job("读取动作目录…",scan,show)

    def page_count(self):
        if self.source.get() == HUMANO_NAME:
            return len(self.humano.pages)
        return math.ceil(len(self.matches)/PAGE_SIZE)

    def show_page(self,page):
        name,matches = self.source.get(),self.matches
        pages = self.page_count()
        self.page = max(0,min(page,pages-1))
        if name == HUMANO_NAME:
            self.items = self.humano.page_items(self.page)
        else:
            start = self.page*PAGE_SIZE
            self.items = matches[start:start+PAGE_SIZE]
        self.listbox.delete(0,"end")
        grades=self.library_grades
        if not grades and self.items and name != HUMANO_NAME:
            ids=[clip_id(e) for e in self.items]
            page_grades=self.catalog.grades_for_page(ids)
            grades={e.key:page_grades.get(key) for e,key in zip(self.items,ids)}
        for i,e in enumerate(self.items):
            path = Path(e.key)
            label = ("/".join(path.with_suffix("").parts[3:])
                     if e.dataset == NAMES[0] else path.stem)
            if e.dataset == HUMANO_NAME:
                label = self.humano.label(e)
            elif e.dataset==NAMES[2]:
                label += ("    仅视频    " if path.suffix==".mp4" else "    ")+self.episode_labels.get(path.stem,"任务映射待核")
            grade=grades.get(e.key) or "未评级"
            self.listbox.insert("end",f"  [{grade}]  {label}")
            if self.entry and self.entry.dataset==e.dataset and self.entry.key==e.key:
                self.listbox.selection_set(i)
        self.page_label.configure(text=f"{self.page+1 if pages else 0} / {pages}")
        self.status.set(f"{name} · 匹配 {len(matches):,} 条 · 本页 {len(self.items)} 条 · 点击页码跳转")
        need_preview = self.entry is None or (name == HUMANO_NAME and self.entry not in self.items)
        if self.items and need_preview and not self.refresh_pending and not self.busy:
            self.listbox.selection_set(0)
            self.listbox.see(0)
            self.load(self.items[0])
        elif not self.items and self.entry is None:
            self.caption.configure(text=f"{name} · 当前筛选无匹配动作")
            self.resize_stage()

    def turn(self,step):
        if not self.busy:
            self.show_page(max(0,self.page+step))

    def jump_page(self):
        if self.busy or not getattr(self, "matches", None):
            return
        hint = self.humano.page_hint if self.source.get() == HUMANO_NAME else None
        ui.jump_dialog(self.root, self.page, self.page_count(), self.show_page, hint)

    def select(self,_):
        sel = self.listbox.curselection()
        if sel:
            selected = self.items[sel[0]]
            if self.busy and self.loading_entry:
                if selected != self.loading_entry or self.next_entry is not None:
                    self.next_entry = selected
                    self.cancel_scan.set()
            elif not self.busy and (not self.entry or self.entry.key!=selected.key or self.pair_errors):
                self.load(selected)

    def load(self,e,bundle=None,indexed=False,start_frame=0):
        previous_quality_id = clip_id(self.entry) if self.entry and self.entry.dataset != HUMANO_NAME else None
        self.cancel_scan.clear()
        if e.dataset==NAMES[1] and not bundle and e.offset<0 and e.variant in self.pair_jobs:
            self.pair_stop.set()
        self.loading_entry = e
        def read():
            nonlocal e,bundle
            if e.dataset == HUMANO_NAME:
                return HumanoEpisode(self.humano.library.takes[e.key]), []
            if indexed:
                uid = hashlib.sha256(e.key.encode()).hexdigest()[:16]
                for candidate in self.shelves.root.glob("**/"+e.dataset+"/*-"+uid+"/record.json"):
                    if json.loads(candidate.read_text())["entry"]["key"]==e.key:
                        bundle = candidate.parent
                        break
            path = bundle/Path(e.key).name if bundle else None
            if e.dataset == NAMES[2]:
                p = path or EVERY/e.key
                if p.suffix==".mp4":
                    rec=VideoEpisode(p)
                    meta=EVERY/"meta"
                    episodes, tasks = meta/"episodes.jsonl", meta/"tasks.jsonl"
                    labels = (episode_labels(meta, episodes.stat().st_mtime_ns, tasks.stat().st_mtime_ns)
                              if episodes.is_file() and tasks.is_file() else {})
                    task=labels.get(Path(e.key).stem)
                    if task:
                        rec.note=Note("发布任务  ·  "+task,"该任务来自官方 episode 表。配套关节轨迹到位后可核对文件内任务号。")
                    return rec,[p]
                media = sorted(bundle.glob("*.mp4")) if bundle else videos(p)
                rec = Episode(p)
                rec.object_tracks = position_tracks(rec)
                tasks = EVERY/"meta"/"tasks.jsonl"
                rec.task_notes = task_notes(tasks,tasks.stat().st_mtime_ns) if tasks.is_file() else {}
                return rec,media
            if path:
                payload = path.read_bytes()
            elif e.dataset == NAMES[0]:
                payload = self.phuma_zip().read(e.key)
            elif e.offset < 0:
                source = self.pair_sources[e.variant]
                with source.lock:
                    source.prepare()
                    found = source.locate(e.key,self.cancel_scan)
                    if found is None:
                        return None
                    e = found
                    payload = source.archive.read(e)
            else:
                payload = self.archive(e.variant).read(e)
            rec = Skeleton(payload) if e.variant.startswith("soma_") else RobotRecord(e,payload)
            if e.dataset==NAMES[1]:
                rec.note = seed_note(SEED,e)
            elif e.dataset==NAMES[0]:
                rec.note = grab_note(e)
                rec.object_tracks = position_tracks(rec)
            return rec,[]
        def fail():
            superseded = self.next_entry is not None
            ready(None)
            return superseded
        def ready(result):
            self.loading_entry = None
            if self.next_entry is not None:
                if result and isinstance(result[0], HumanoEpisode):
                    result[0].close()
                next_entry,self.next_entry = self.next_entry,None
                self.load(next_entry)
                return
            if result is None:
                if self.entry and self.entry.dataset==NAMES[1] and self.pair_stop.is_set():
                    self.start_companions(self.entry)
                if self.entry is None:
                    self.caption.configure(text=f"{e.dataset} · 请选择动作")
                    self.resize_stage()
                self.status.set("已停止定位压缩包成员，可选择其他动作")
                return
            if isinstance(result[0], HumanoEpisode) and "humano" not in self.scenes:
                try:
                    scene = RobotScene("g1", model_path(HUMANO,CACHE), joint_names=JOINT_NAMES)
                    scene.option.sitegroup[:] = 0
                    self.scenes["humano"] = scene
                except Exception:
                    result[0].close()
                    raise
            self.pair_stop.set()
            self.pairs,self.pair_jobs,self.pair_errors = {},{},{}
            if self.field_win:
                self.field_win.destroy()
                self.field_win = None
            self.close_video()
            self.close_depth()
            if isinstance(self.record, HumanoEpisode):
                self.record.close()
            self.record,self.media = result
            tactile = getattr(self.record,"tactile",None)
            available = tactile is not None and not tactile.message
            if self.touch:
                if available:
                    self.touch.bind_record()
                else:
                    self.touch.close()
            self.extras["触觉热图"].configure(text="触觉热图" if available else "无触觉",
                                             style="Active.TButton" if available else "TButton")
            self.last_note = None
            self.note_panel.pack_forget()
            self.entry,self.bundle = e,bundle
            self.clay_photos.clear()
            self.objects.reset(self.record)
            row = self.show_quality()
            if self.queue and row:
                self.queue.sync_playback(row,previous_quality_id)
            self.channels = False
            self.extras["通道图"].configure(text="通道图")
            self.update_shelf_sample()
            self.inspect.state(["!disabled"])
            for title,enabled in [("触觉热图",e.dataset==NAMES[2]),("视频",bool(self.media)),("深度图",isinstance(self.record,Episode)),
                                  ("专用视图",e.dataset==NAMES[0] and not bundle),
                                  ("人体表面",e.dataset==NAMES[1]),
                                  ("通道图",isinstance(self.record,Episode) and self.record.motion is not None)]:
                button = self.extras[title]
                button.pack_forget()
                if enabled:
                    button.pack(side="right",padx=(0,6))
            motion = getattr(self.record,"motion",None)
            if isinstance(self.record, HumanoEpisode):
                self.humano.plots.pack(before=self.transport,fill="x")
                self.humano.trace = None
            elif motion is not None:
                robot = motion.clip.robot
                if robot not in self.scenes:
                    self.scenes[robot] = RobotScene(robot,resolve_model(robot))
                if isinstance(self.record,Episode):
                    scene = self.scenes[robot]
                    motion.root[~self.record.valid_base] = scene.model.qpos0[scene.root_address:scene.root_address+3]
            if e.dataset == NAMES[1]:
                self.pairs[e.variant] = self.record
                self.start_companions(e)
            self.scale.configure(to=self.record.frames-1)
            self.seek(start_frame)
            self.status.set(str(bundle or e.key))
            if self.media:
                self.open_video()
            if self.tactile_target == Path(e.key).stem and e.dataset == NAMES[2]:
                self.tactile_target = None
                self.open_touch()
                if self.touch:
                    self.touch.jump(tactile.peak_frame)
        self.job("读取样本…",read,ready,fail)

    def start_companions(self,entry):
        stop = self.pair_stop = Event()
        def companion(variant):
            key = paired_paths(SEED,entry)[variant]
            if not key:
                raise ValueError(f"元数据未提供 {LABELS[variant]} 路径")
            return self.pair_sources[variant].load(key,self.shelves.root,stop)
        self.pair_errors.clear()
        self.pair_jobs = {v:self.pair_pool.submit(companion,v) for v in VARIANTS if v not in self.pairs}

    def classic(self):
        args = ["--clip",self.entry.key,"--robot",self.entry.variant] if self.entry and self.entry.dataset == NAMES[0] and not self.bundle else ["--robot","g1"]
        subprocess.Popen([sys.executable,str(HERE/"player.py"),*args])

    def pause(self):
        self.playing = False
        self.play_button.configure(text="▶  播放")
        if self.touch:
            self.touch.sync_play()

    def toggle(self):
        if self.record and not self.busy:
            if self.frame == self.record.frames-1:
                self.seek(0)
            self.anchor = time.monotonic()-self.frame/self.record.fps
            self.playing = not self.playing
            self.play_button.configure(text="Ⅱ  暂停" if self.playing else "▶  播放")
            if self.touch:
                self.touch.sync_play()

    def scrub(self):
        if self.record:
            self.seek(self.scale.get())

    def seek(self,i):
        if not self.record:
            return
        self.frame = max(0,min(int(i),self.record.frames-1))
        self.scale.set(self.frame)
        self.draw()

    def tick(self):
        try:
            changed = False
            for variant,job in list(self.pair_jobs.items()):
                if job.done():
                    del self.pair_jobs[variant]
                    try:
                        paired = job.result()
                        if variant=="g1" and "g1" not in self.scenes:
                            self.scenes["g1"] = RobotScene("g1",resolve_model("g1"))
                        self.pairs[variant] = paired
                    except CancelledError:
                        self.pair_errors[variant] = "已停止上一次定位"
                    except Exception as exc:
                        self.pair_errors[variant] = str(exc)
                    changed = True
            if changed or (self.pair_jobs and not self.playing and time.monotonic()-getattr(self,"pair_update",0)>2):
                self.pair_update = time.monotonic()
                self.draw()
            if self.busy and self.loading_entry and self.loading_entry.dataset==NAMES[1]:
                e = self.loading_entry
                self.status.set(f"正在读取 {Path(e.key).name} · {LABELS[e.variant]} 已索引 {self.pair_sources[e.variant].count:,} 项")
            if self.playing:
                frame = int((time.monotonic()-self.anchor)*self.record.fps)
                if frame != self.frame:
                    self.seek(frame)
                if self.frame == self.record.frames-1:
                    self.pause()
        except Exception as exc:
            self.pause()
            self.status.set(str(exc))
        self.root.after(32,self.tick)

    def toggle_channels(self):
        self.channels = not self.channels
        self.extras["通道图"].configure(text="机器人" if self.channels else "通道图")
        self.draw()

    def draw(self):
        c,r,i = self.canvas,self.record,self.frame
        w,h = max(320,c.winfo_width()),max(240,c.winfo_height())
        c.delete("all")
        body = isinstance(r,Episode) and r.motion is not None and r.valid_body[i] and not self.channels
        if isinstance(r, HumanoEpisode):
            self.humano.draw(r, i, w, max(80,c.winfo_height()))
        elif self.entry.dataset == NAMES[1]:
            self.draw_pairs(w,h,i/r.fps)
        elif isinstance(r,RobotRecord) or body:
            scene = self.scenes[r.motion.clip.robot]
            scene.pose(r.motion,i); scene.center()
            pic = Image.fromarray(scene.draw(min(w,1000),min(h,700)))
            self.photo = ImageTk.PhotoImage(pic)
            c.create_image(w/2,h/2,image=self.photo)
            if body:
                label = "实测里程计" if r.valid_base[i] else "固定基座（里程计缺失）"
                if hasattr(r,"hip_layout"):
                    label += " · "+r.hip_layout
                c.create_text(12,12,anchor="nw",fill="white",text=f"{scene.robot.upper()}  ·  {label}")
                if "observation.hand_joints" in r.fields:
                    hand = np.asarray(r.raw(i,"observation.hand_joints"),dtype=float).ravel()
                    if len(hand) in (12,14):
                        for side,values in enumerate(np.split(hand,2)):
                            x = 12+side*w/2
                            c.create_rectangle(x,h-54,x+w/2-22,h-6,fill=ui.INPUT,outline=ui.LINE)
                            c.create_text(x+6,h-44,text=("左手","右手")[side],anchor="w",fill=ui.TEXT)
                            for j,value in enumerate(values):
                                if np.isfinite(value):
                                    c.create_text(x+8+j*(w/2-32)/len(values),h-21,anchor="w",
                                                  text=f"{value:.2f}",fill=ui.CYAN,font=(ui.MONO,9))
        elif isinstance(r,VideoEpisode):
            c.create_text(w/2,h/2,text="当前只有第一视角视频，关节轨迹待下载",fill=ui.MUTED)
        elif isinstance(r,Skeleton):
            points = r.points(i)
            x,y,z = (points-points[0]).T
            scale = min(w,h)/240
            xy = np.column_stack((w/2+(x*.866+z*.5)*scale,h*.55-y*scale))
            for j,p in enumerate(r.parents):
                if p>=0:
                    c.create_line(*xy[p],*xy[j],fill="#75dad2",width=2)
        else:
            keys = [k for k in r.signals.column_names if k.endswith("_joints") or k=="action"]
            for n,k in enumerate(keys):
                val = np.asarray(r.raw(i,k),dtype=float).ravel()
                y = (n+.5)*h/len(keys)
                c.create_text(12,y-h/len(keys)*.4,text=k,anchor="w",fill="white")
                c.create_line(12,y,w-12,y,fill="#61727f")
                for j,v in enumerate(val):
                    if np.isfinite(v):
                        x = 15+j*(w-30)/max(1,len(val))
                        c.create_line(x,y,x,y-np.tanh(v)*h/(len(keys)*2.8),fill="#75dad2",width=5)
        if isinstance(r, HumanoEpisode):
            self.caption.configure(text=f"{r.take.number}   /   {Path(self.entry.key).name}")
            self.readout.configure(text=f"帧 {i:,} / {r.frames-1:,}   ·   {i/r.fps:.2f} s")
        else:
            self.caption.configure(text=f"{self.entry.dataset}   /   {Path(self.entry.key).name}")
            self.readout.configure(text=f"{i+1:,} / {r.frames:,}   ·   {i/r.fps:.2f} s")
        self.draw_note()
        self.objects.update(i)
        if self.touch:
            self.touch.draw()
        if self.field_win:
            self.draw_field()
        if self.depth_win:
            depth = r.depth(i)
            if depth.size == 0:
                depth = np.zeros((1,1))
            valid = depth[np.isfinite(depth) & (depth>0)]
            maximum = np.percentile(valid,98) if valid.size else 1
            image = np.clip(np.nan_to_num(depth)/maximum*255,0,255).astype("uint8")
            self.depth_photo = ImageTk.PhotoImage(Image.fromarray(image))
            self.depth_label.configure(image=self.depth_photo)
        if self.video is not None:
            import cv2
            pos = round(i/r.fps*self.video_fps)
            if int(self.video.get(cv2.CAP_PROP_POS_FRAMES)) != pos:
                self.video.set(cv2.CAP_PROP_POS_FRAMES,pos)
            ok,img = self.video.read()
            if ok:
                self.vphoto = ImageTk.PhotoImage(Image.fromarray(cv2.cvtColor(img,cv2.COLOR_BGR2RGB)))
                self.vlabel.configure(image=self.vphoto,text="")
            else:
                self.vlabel.configure(image="",text="该时间点没有视频帧")

    def current_note(self):
        r = self.record
        if isinstance(r, HumanoEpisode):
            take = r.take
            initial = {"open":"已打开", "closed":"已关闭"}.get(take.initial, take.initial)
            title = f"{take.label}   /   {take.fps:g} Hz"
            if initial:
                title += f"   /   初始状态 {initial}"
            return Note(title, r.instructions[self.frame])
        if isinstance(r,Episode) and getattr(r,"task_notes",None) and "task_index" in r.fields:
            return r.task_notes.get(r.raw(self.frame,"task_index"))
        return getattr(r,"note",None)

    def draw_note(self):
        if self.record is None:
            return
        note = self.current_note()
        if note is None:
            if self.last_note is not None:
                self.note_panel.pack_forget()
                self.last_note = None
            return
        phase = note.phase(self.frame/self.record.fps)
        width = self.note_track.winfo_width()
        state = (note,phase,width)
        if self.last_note == state:
            return
        self.last_note = state
        self.note_panel.pack(before=self.transport,fill="x")
        self.note_title.configure(text=note.title)
        text = note.description
        if phase is not None:
            start,end,label = note.events[phase]
            text = f"{start:g}–{end:g} s   {label}"
        self.note_body.configure(text=text)
        self.note_track.delete("all")
        if note.events:
            self.note_track.pack(fill="x",pady=(3,0))
            scale = width*self.record.fps/self.record.frames
            for n,(start,end,_) in enumerate(note.events):
                self.note_track.create_rectangle(start*scale,2,end*scale,10,
                    fill=ui.CYAN if n==phase else ui.HOVER,outline=ui.INPUT)
        else:
            self.note_track.pack_forget()

    def jump_interaction(self,event):
        self.pause()
        self.seek(self.record.frames*event.x/max(1,self.note_track.winfo_width()))

    def toggle_clay(self):
        self.clay_enabled = not self.clay_enabled
        self.extras["人体表面"].configure(text="显示骨架" if self.clay_enabled else "显示黏土人体")
        self.draw()

    def draw_pairs(self,w,h,seconds):
        c = self.canvas
        cell = w/3
        for n,v in enumerate(VARIANTS):
            x = cell*(n+.5)
            rec = self.pairs.get(v)
            idx = round(seconds*rec.fps) if rec else 0
            if rec is None:
                text = self.pair_errors.get(v) or f"定位同一动作…\n已索引 {self.pair_sources[v].count:,} 项"
                c.create_text(x,h/2,text=text,fill=ui.MUTED,width=int(cell)-12)
            elif idx >= rec.frames:
                c.create_text(x,h/2,text="此表示已结束",fill=ui.MUTED)
            elif v=="g1":
                scene = self.scenes["g1"]
                scene.pose(rec.motion,idx);scene.center()
                pic = Image.fromarray(scene.draw(int(cell),min(h-32,700)))
                self.photo = ImageTk.PhotoImage(pic)
                c.create_image(x,h/2+12,image=self.photo)
            elif self.clay_enabled and not self.clay_error:
                try:
                    if self.clay is None:
                        self.clay = ClayView(SEED/"soma_shapes/soma_base_rig/soma_base_skel_minimal.usd")
                    color = (.73,.59,.48) if n==1 else (.61,.68,.76)
                    note = self.current_note()
                    pic = self.clay.render(rec,idx,int(cell),h-38,color,note.props if note else ())
                    self.clay_photos[v] = ImageTk.PhotoImage(pic)
                    c.create_image(x,h/2+13,image=self.clay_photos[v])
                except ValueError as exc:
                    c.create_text(x,h/2,text=str(exc),fill=ui.MUTED,width=int(cell)-12)
                except Exception as exc:
                    self.clay_error = str(exc)
                    self.status.set(f"SOMA 表面不可用 · {exc}")
                    self.root.after_idle(self.resize_stage)
            else:
                points = rec.points(idx)
                px,py,pz = (points-points[0]).T
                scale = min(cell/180,(h-50)/225)
                valid = np.isfinite(points).all(axis=1)
                if valid.any():
                    center = (py[valid].max()+py[valid].min())/2
                    xy = np.column_stack((x+(px*.866+pz*.5)*scale,h*.52-(py-center)*scale))
                    for j,parent in enumerate(rec.parents):
                        if parent>=0 and valid[parent] and valid[j]:
                            c.create_line(*xy[parent],*xy[j],fill=ui.CYAN if n==1 else "#c0c9ff",width=2)
                else:
                    c.create_text(x,h/2,text="本帧无有效关节",fill=ui.MUTED)
            label = LABELS[v] + (" · 骨架" if n and (self.clay_error or not self.clay_enabled) else "")
            c.create_text(x,12,text=label,fill=ui.TEXT,anchor="n")
            if n:
                c.create_line(cell*n,0,cell*n,h,fill=ui.LINE)

    def field_window(self):
        if not self.record:
            return
        if self.field_win:
            self.field_win.lift()
            return
        win = self.field_win = tk.Toplevel(self.root)
        win.title("同步字段视图")
        row = ui.heading(win,"同步字段")
        self.field_box = self.combo(row,self.record.fields,self.draw_field)
        self.field_box.configure(width=34)
        if isinstance(self.record,Episode):
            self.field_box.set("observation.hand_joints" if "observation.hand_joints" in self.record.fields else self.record.fields[0])
        self.field_canvas = tk.Canvas(win,width=600,height=340,bg=ui.INPUT,highlightthickness=0)
        self.field_canvas.pack(fill="both",expand=True)
        def close():
            self.field_win = None
            win.destroy()
        win.protocol("WM_DELETE_WINDOW",close)
        self.draw_field()

    def draw_field(self):
        field = self.field_box.get()
        c = self.field_canvas
        c.delete("all")
        w,h = max(300,c.winfo_width()),max(200,c.winfo_height())
        if isinstance(self.record,Episode) and field=="observation.depth.egocentric":
            value = self.record.depth(self.frame)
        else:
            value = self.record.raw(self.frame,field)
        if value is None or not np.size(value):
            c.create_text(w/2,h/2,text="该帧无记录",fill=ui.MUTED)
            return
        if isinstance(value,str):
            c.create_text(w/2,h/2,text=value,fill=ui.TEXT,font=(ui.FONT,14))
            return
        a = np.asarray(value,dtype=float)
        good = a[np.isfinite(a)]
        if not good.size:
            c.create_text(w/2,h/2,text="该帧无有效数值",fill=ui.MUTED)
            return
        lo,hi = good.min(),good.max()
        if field=="observation.lidar" and a.ndim==2 and a.shape[1]>=3:
            from PIL import ImageDraw
            pic = Image.new("RGB",(w,h),ui.INPUT)
            pen = ImageDraw.Draw(pic)
            pts = a[np.isfinite(a).all(axis=1)]
            if len(pts):
                extent = max(np.percentile(abs(pts[:,:2]),98),1e-9)
                scale = min(w,h-42)/(2*extent)
                for x,y,z in pts:
                    pen.point((w/2+x*scale,h/2-y*scale),fill=ui.CYAN)
            self.field_photo = ImageTk.PhotoImage(pic)
            c.create_image(0,0,anchor="nw",image=self.field_photo)
        elif a.ndim>=2:
            gray = np.clip((np.nan_to_num(a)-lo)/max(hi-lo,1e-9)*255,0,255).astype("uint8")
            pic = Image.fromarray(gray.reshape(-1,gray.shape[-1]))
            pic = pic.resize((max(1,min(w-20,int((h-45)*pic.width/pic.height))),h-45),Image.Resampling.NEAREST)
            self.field_photo = ImageTk.PhotoImage(pic)
            c.create_image(w/2,h/2+14,image=self.field_photo)
        elif a.size==1:
            c.create_text(w/2,h/2,text=f"{a.item():.8g}",font=(ui.MONO,24),fill=ui.CYAN)
        else:
            y = h*.54
            c.create_line(10,y,w-10,y,fill=ui.LINE)
            for j,v in enumerate(a):
                if np.isfinite(v):
                    x = 12+(w-24)*(j+.5)/len(a)
                    c.create_line(x,y,x,y-v/max(abs(lo),abs(hi),1e-9)*h*.36,fill=ui.CYAN,width=max(2,min(16,int(w/len(a)*.65))))
        c.create_text(10,10,anchor="nw",fill=ui.TEXT,text=f"帧 {self.frame}    {a.shape}    范围 {lo:.5g} … {hi:.5g}")

    def close_video(self):
        if self.video is not None:
            self.video.release()
            self.video = None
        if self.video_win:
            self.video_win.destroy()
            self.video_win = None

    def close_depth(self):
        if self.depth_win:
            self.depth_win.destroy()
            self.depth_win = None

    def open_touch(self):
        if self.touch:
            self.touch.win.lift()
            return
        data = getattr(self.record,"tactile",None)
        if data is None or data.message:
            self.status.set(data.message if data else "仅视频记录没有触觉数据")
            return
        try:
            self.touch = TactileWindow(self)
        except Exception as exc:
            messagebox.showerror("Dex3-1 触觉热图",str(exc),parent=self.root)

    def open_depth(self):
        if not isinstance(self.record,Episode) or "observation.depth.egocentric" not in self.record.fields:
            self.status.set("当前动作没有深度记录")
            return
        if not self.depth_win:
            self.depth_win = tk.Toplevel(self.root)
            self.depth_win.title("第一视角 · 实测深度")
            self.depth_win.protocol("WM_DELETE_WINDOW",self.close_depth)
            self.depth_label = ttk.Label(self.depth_win)
            self.depth_label.pack()
        self.draw()

    def open_video(self):
        if not getattr(self,"media",[]):
            self.status.set("此样本没有已下载的配套视频")
            return
        import cv2
        self.close_video()
        win = self.video_win = tk.Toplevel(self.root)
        win.title("同步视频")
        def switch():
            if self.video is not None:
                self.video.release()
            self.video = cv2.VideoCapture(str(self.media[box.current()]))
            self.video_fps = self.video.get(cv2.CAP_PROP_FPS) or self.record.fps
            self.draw()
        box = self.combo(win,[p.parent.name+"/"+p.name for p in self.media],switch)
        self.vlabel = ttk.Label(win); self.vlabel.pack()
        win.protocol("WM_DELETE_WINDOW",self.close_video)
        switch()

    def raw_window(self):
        if not self.record or self.busy:
            return
        self.pause()
        win = tk.Toplevel(self.root); win.title("原始记录")
        win.geometry("820x540")
        record,frame = self.record,self.frame
        card = ui.panel(win); card.pack(fill="both",expand=True,padx=14,pady=14)
        head = ui.heading(card,"原始记录")
        ttk.Label(head,text=f"FRAME  {frame:,}",style="Readout.TLabel").pack(side="right")
        ttk.Label(card,text=self.entry.key,style="Muted.TLabel",wraplength=730).pack(fill="x",padx=16)
        bar = ttk.Frame(card,padding=(14,10)); bar.pack(fill="x")
        ttk.Label(bar,text="字段",style="Muted.TLabel").pack(side="left",padx=(0,8))
        page = ttk.Label(bar,style="Muted.TLabel"); page.pack(side="right")
        body = tk.Text(card,width=70,height=16,wrap="char",bg=ui.INPUT,fg=ui.CYAN,
                       bd=0,highlightthickness=0,padx=14,pady=12,font=(ui.MONO,11))
        body.pack(fill="both",expand=True,padx=14,pady=(0,14))
        offset = tk.IntVar(value=0)
        def display():
            pos = offset.get()
            body.configure(state="normal")
            body.delete("1.0","end"); body.insert("1.0",win.value[pos:pos+8000])
            body.configure(state="disabled")
            page.configure(text=f"{pos//8000+1} / {max(1,math.ceil(len(win.value)/8000))}")
        def field():
            value = record.raw(frame,box.get())
            if hasattr(value,"tolist"):
                value = value.tolist()
            win.value = json.dumps(value,ensure_ascii=False,indent=2)
            offset.set(0); display()
        def step(amount):
            offset.set(max(0,min((len(win.value)-1)//8000*8000,offset.get()+amount)))
            display()
        box = self.combo(bar,record.fields,field)
        box.configure(width=32)
        if "frame_index" in record.fields:
            box.set("frame_index")
        self.button(bar,"上一页",lambda:step(-8000)); self.button(bar,"下一页",lambda:step(8000))
        field()

    def shelf(self):
        if self.shelf_win and self.shelf_win.winfo_exists():
            self.shelf_win.lift(); self.tree_refresh(); return
        win = self.shelf_win = tk.Toplevel(self.root)
        win.title("审核分类"); win.geometry("860x590"); win.minsize(620,400)
        card = ui.panel(win); card.pack(fill="both",expand=True,padx=14,pady=14)
        head = ui.heading(card,"审核分类")
        ttk.Button(head,text="新建子文件夹",command=self.new_folder).pack(side="right")
        self.shelf_sample = ttk.Label(card,style="Muted.TLabel",wraplength=740)
        self.shelf_sample.pack(fill="x",padx=16,pady=(0,10))
        browser = ttk.Frame(card,padding=(14,0)); browser.pack(fill="both",expand=True)
        self.tree = ttk.Treeview(browser,show="tree",selectmode="browse")
        scroll = ttk.Scrollbar(browser,command=self.tree.yview); scroll.pack(side="right",fill="y")
        self.tree.configure(yscrollcommand=scroll.set)
        self.tree.pack(fill="both",expand=True)
        self.tree.bind("<<TreeviewOpen>>",lambda _:self.expand(self.tree.focus()))
        self.tree.bind("<Double-1>",self.reopen)
        bar = ttk.Frame(card,padding=(12,10)); bar.pack(fill="x")
        self.button(bar,"移入所选分类",self.file_current,"Primary.TButton")
        self.button(bar,"移入回收站",lambda:self.file_current(True),"Danger.TButton")
        ttk.Button(bar,text="刷新目录",command=self.tree_refresh).pack(side="right")
        self.tree_refresh()

    def expand(self,node):
        if not node or not Path(node).is_dir():
            return
        for child in self.tree.get_children(node):
            self.tree.delete(child)
        if (Path(node)/"record.json").exists():
            return
        for p in sorted(Path(node).iterdir()):
            if p.is_dir() and not p.name.startswith("."):
                self.tree.insert(node,"end",iid=str(p),text=p.name)
                if not (p/"record.json").exists():
                    self.tree.insert(str(p),"end",text="…")

    def tree_refresh(self):
        self.update_shelf_sample()
        tree = self.tree
        tree.delete(*tree.get_children())
        top = str(self.shelves.root)
        tree.insert("","end",iid=top,text="审核分类",open=True)
        self.expand(top); tree.selection_set(top)

    def update_shelf_sample(self):
        if self.shelf_win and self.shelf_win.winfo_exists():
            sample = self.entry.key if self.entry else "请先选择动作"
            self.shelf_sample.configure(text=f"当前样本   {sample}")

    def selected_category(self):
        sel = self.tree.selection()
        p = Path(sel[0]) if sel else self.shelves.root
        if not p.is_dir() or p.name in NAMES or (p/"record.json").exists():
            raise ValueError("请选择分类文件夹")
        return self.shelves.inside(p)

    def new_folder(self):
        try:
            parent = self.selected_category()
            name = simpledialog.askstring("新建子分类",str(parent),parent=self.shelf_win)
            if name:
                folder = self.shelves.folder(parent,name.strip())
                self.expand(str(parent)); self.tree.item(str(parent),open=True)
                self.tree.selection_set(str(folder))
        except Exception as exc:
            messagebox.showerror("分类",str(exc))

    def reopen(self,event):
        item = self.tree.identify_row(event.y)
        if self.source.get() == HUMANO_NAME:
            return
        if item and (Path(item)/"record.json").is_file() and not self.busy:
            p = self.shelves.inside(Path(item))
            e = Entry(**json.loads((p/"record.json").read_text())["entry"])
            self.load(e,p)

    def file_current(self,trash=False):
        if self.busy or self.entry is None or self.entry.dataset == HUMANO_NAME:
            return
        try:
            cat = self.shelves.root/TRASH if trash else self.selected_category()
        except ValueError as exc:
            self.status.set(str(exc)); return
        e,bundle = self.entry,self.bundle
        if not messagebox.askyesno("移动真实样本",f"{e.key}\n→ {cat/e.dataset}\n确认移动？",parent=self.shelf_win):
            return
        def move():
            if bundle:
                return curate(self.shelves,cat,e,bundle=bundle)
            if e.dataset == NAMES[2]:
                path = EVERY/e.key
                if path.suffix == ".mp4":
                    if (EVERY/episode_key(e.key)).is_file():
                        raise ValueError("配套轨迹已到位，请重新打开该条记录以一同移动。")
                    return curate(self.shelves,cat,e,files=[path])
                return curate(self.shelves,cat,e,files=[path,*videos(path)])
            if e.dataset == NAMES[0]:
                archive = PHUMA_ZIP
                payload = self.phuma_zip().read(e.key)
                self.phuma_archive.close()
                self.phuma_archive = None
            else:
                archive = SEED/(e.variant+".tar.gz")
                source = self.pair_sources[e.variant]
                with source.lock:
                    source.prepare()
                    reader = source.archive if e.key in source.by_key else self.archive(e.variant)
                    payload = reader.read(e)
                    source.archive.close()
                    source.archive = None
                early = self.sources.pop(e.variant,None)
                if early:
                    early.close()
            return curate(self.shelves,cat,e,archive=archive,payload=payload)
        def done(path):
            if self.entry is e:
                self.bundle = path
                self.media = sorted(path.glob("*.mp4"))
                self.caption.configure(text=f"已移动 · {path}")
            if self.shelf_win.winfo_exists():
                self.tree_refresh()
            if not self.refresh_pending:
                self.refresh(self.page if e.dataset != NAMES[1] else 0)
        self.job("正在移动并校验样本，归档内动作需要重写源压缩包…",move,done,view_only=False)

    def close(self):
        if self.busy:
            self.status.set("当前操作完成后可关闭窗口")
            return
        self.pair_stop.set()
        if self.queue:
            self.queue.close()
        self.objects.close()
        if self.touch:
            self.touch.close()
        if self.clay:
            self.clay.close()
        self.pair_pool.shutdown(wait=True,cancel_futures=True)
        for source in self.pair_sources.values():
            if source.archive:
                source.archive.close()
        self.close_video()
        if isinstance(self.record,HumanoEpisode):
            self.record.close()
        for arc in self.sources.values():
            arc.close()
        for scene in self.scenes.values():
            scene.close()
        self.pool.shutdown()
        if self.phuma_archive:
            self.phuma_archive.close()
        self.lock.close()
        self.root.destroy()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="全身动作审核播放器")
    start = parser.add_mutually_exclusive_group()
    start.add_argument("--humano", action="store_true", help="直接打开 HUMANO 训练示范")
    start.add_argument("--tactile", type=int, metavar="EPISODE",
                        help="打开 Humanoid Everyday 指定编号的双手触觉热图，定位到峰值帧")
    args = parser.parse_args()
    if not ROOT.is_dir():
        parser.error(f"数据目录不存在 {ROOT}")
    window = tk.Tk()
    try:
        Review(window, tactile_episode=args.tactile, humano=args.humano)
    except BlockingIOError:
        messagebox.showinfo("审核","已有审核窗口打开"); sys.exit(0)
    window.mainloop()
