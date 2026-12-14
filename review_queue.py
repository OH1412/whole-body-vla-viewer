"""Interactive clip review against the same catalog used by the archive CLI."""
from concurrent.futures import ThreadPoolExecutor
import json
import subprocess
import sys
import tkinter as tk
from tkinter import ttk
from tkinter.scrolledtext import ScrolledText

import review_theme as ui
from review_catalog import CATEGORIES, GRADES, PENDING, SOURCES, clip_id


class ReviewQueue:
    def __init__(self, player, catalog):
        self.player, self.catalog = player, catalog
        self.win = tk.Toplevel(player.root)
        self.win.title('统一分类与质量复审')
        self.win.geometry('1040x710')
        self.win.minsize(800,580)
        self.pool = ThreadPoolExecutor(max_workers=2)
        self.win.protocol('WM_DELETE_WINDOW', self.close)
        self.selected = None
        self.revision = self.page = 0
        self.page_size = 60
        filters = ttk.Frame(self.win,padding=10)
        filters.pack(fill='x')
        self.filters = {}
        for name, label, options in [('source','来源',tuple(SOURCES.values())), ('grade','归档',GRADES),
                                     ('category','粗分类',CATEGORIES)]:
            ttk.Label(filters,text=label).pack(side='left',padx=(6,2))
            box = ttk.Combobox(filters,state='readonly',values=('全部',*options),width=14)
            box.set('全部')
            box.pack(side='left')
            box.bind('<<ComboboxSelected>>',lambda _:self.refresh())
            self.filters[name] = box
        ttk.Label(filters,text="物体").pack(side="left",padx=(6,2))
        objects=ttk.Combobox(filters,values=("全部",*catalog.facet_values("object")),width=15)
        objects.set("全部")
        objects.pack(side="left")
        objects.bind("<<ComboboxSelected>>",lambda _:self.refresh())
        objects.bind("<Return>",lambda _:self.refresh())
        self.filters["object_name"]=objects
        branches=ttk.Frame(self.win,padding=(10,0,10,6))
        branches.pack(fill="x")
        self.branch_keys=("major","family","action","detail")
        for i,(key,label,width) in enumerate(zip(self.branch_keys,
                ("动作大类","动作组","动作类型","具体任务或动作"),(14,14,15,22))):
            ttk.Label(branches,text=label).grid(row=0,column=i*2,padx=(6,2))
            box=ttk.Combobox(branches,state="readonly",width=width)
            box.grid(row=0,column=i*2+1,sticky="ew")
            branches.columnconfigure(i*2+1,weight=1)
            box.configure(values=("全部",*catalog.facet_values(key)) if i==0 else ("全部",))
            box.set("全部")
            box.bind("<<ComboboxSelected>>",lambda _,n=i:self.branch_changed(n))
            self.filters[key]=box
        filters = ttk.Frame(self.win,padding=(10,0,10,6))
        filters.pack(fill="x")
        ttk.Label(filters,text="推荐等级").pack(side="left",padx=(6,2))
        rec_filter = ttk.Combobox(filters,state="readonly",values=("全部",*GRADES[:3]),width=6)
        rec_filter.current(0)
        rec_filter.pack(side="left")
        rec_filter.bind("<<ComboboxSelected>>",lambda _:self.refresh())
        self.filters["recommendation"] = rec_filter
        ttk.Label(filters,text="复审范围").pack(side="left",padx=(8,2))
        scope=ttk.Combobox(filters,state="readonly",values=("全部","未人工终审","已人工终审","只核动作","只核质量"),width=11)
        scope.current(1)
        scope.pack(side="left")
        scope.bind("<<ComboboxSelected>>",lambda _:self.refresh())
        self.filters["scope"]=scope
        ttk.Label(filters,text="动作、标签或记录 ID").pack(side="left",padx=(12,2))
        self.search = ttk.Entry(filters,width=16)
        self.search.pack(side='left',fill='x',expand=True,padx=6)
        self.search.bind('<Return>',lambda _:self.refresh())
        ttk.Button(filters,text='搜索',command=self.refresh).pack(side='left')
        ttk.Label(self.win,text="A  通过本表示检查，可作训练候选     B  部分可用，有疑点或缺模态     C  严重失效，保留原始记录",
                  style="Muted.TLabel",padding=(16,0,5,5)).pack(anchor="w")
        panes = ttk.Panedwindow(self.win,orient='horizontal')
        panes.pack(fill='both',expand=True,padx=10)
        left,right = ui.panel(panes),ui.panel(panes)
        panes.add(left,weight=4)
        panes.add(right,weight=6)
        ui.heading(left,'复审队列')
        self.tree = ttk.Treeview(left,columns=('clip','variant','grade'),show='headings',selectmode='browse')
        for key,label,width in [('clip','动作',168),('variant','表示',105),('grade','归档',86)]:
            self.tree.heading(key,text=label)
            self.tree.column(key,width=width,minwidth=50,stretch=key=='clip')
        scroll = ttk.Scrollbar(left,command=self.tree.yview)
        scroll.pack(side='right',fill='y')
        self.tree.configure(yscrollcommand=scroll.set)
        self.tree.pack(fill='both',expand=True)
        self.tree.bind('<<TreeviewSelect>>',self.pick)
        self.tree.bind('<Double-1>',lambda _:self.play())
        nav = ttk.Frame(left)
        nav.pack(fill='x')
        ttk.Button(nav,text='上一页',command=lambda:self.refresh(max(0,self.page-1))).pack(side='left')
        self.page_label = ttk.Label(nav)
        self.page_label.pack(side='left',padx=6)
        self.next = ttk.Button(nav,text='下一页',command=lambda:self.refresh(self.page+1))
        self.next.pack(side='left')
        row = ui.heading(right,'单条终审')
        ttk.Button(row,text='读取播放中的记录',command=self.follow).pack(side='right')
        self.detail = ScrolledText(right,height=10,width=35,wrap='word',bg=ui.INPUT,fg=ui.TEXT,
                                   relief='flat',padx=10,pady=8,font=(ui.FONT,10))
        self.detail.pack(fill='both',expand=True,padx=8)
        controls = ttk.Frame(right,padding=8)
        controls.pack(fill='x')
        self.grade,self.rec = tk.StringVar(),tk.StringVar()
        for title,var,values in [('归档等级',self.grade,GRADES),('推荐等级',self.rec,GRADES[:3])]:
            ttk.Label(controls,text=title).pack(side='left',padx=(4,2))
            ttk.Combobox(controls,state='readonly',textvariable=var,values=values,width=10).pack(side='left')
        labels = ttk.Frame(right,padding=(10,0))
        labels.pack(fill='x')
        self.cats = {}
        for n,cat in enumerate(CATEGORIES):
            value = self.cats[cat] = tk.BooleanVar()
            ttk.Checkbutton(labels,text=cat,variable=value).grid(row=n//3,column=n%3,sticky='w')
        self.note = tk.StringVar()
        line = ttk.Frame(right,padding=8)
        line.pack(fill='x')
        ttk.Label(line,text='终审备注').pack(side='left')
        ttk.Entry(line,textvariable=self.note).pack(side='left',fill='x',expand=True,padx=6)
        actions = ttk.Frame(right,padding=8)
        actions.pack(fill='x')
        ttk.Button(actions,text='播放这条记录',command=self.play).pack(side='left')
        self.focus_button=ttk.Button(actions,text='定位建议帧',command=self.play_focus,state='disabled')
        self.focus_button.pack(side='left',padx=3)
        ttk.Button(actions,text='保存终审',command=self.save,style='Primary.TButton').pack(side='right')
        footer = ttk.Frame(self.win,padding=8)
        footer.pack(fill='x')
        self.status = ttk.Label(footer,style='Muted.TLabel',wraplength=670)
        self.status.pack(side='left',fill='x',expand=True)
        self.export_button = ttk.Button(footer,text='导出当前完整分类',command=self.export)
        self.export_button.pack(side='right')
        self.update_button=ttk.Button(footer,text='补录新下载',command=self.update_downloads)
        self.update_button.pack(side='right',padx=5)
        if not (catalog.folder/'工具/更新动作目录.py').is_file():
            self.update_button.state(['disabled'])
        self.refresh()
        self.follow()

    def branch_changed(self, depth):
        parents=[self.filters[k].get() for k in self.branch_keys[:depth+1]]
        for i in range(depth+1,len(self.branch_keys)):
            key=self.branch_keys[i]
            options=self.catalog.facet_values(key,parents) if i==depth+1 and '全部' not in parents else []
            self.filters[key].configure(values=('全部',*options))
            self.filters[key].set('全部')
        self.refresh()

    def run(self, work, done):
        job = self.pool.submit(work)
        def poll():
            if not job.done():
                self.win.after(60,poll)
                return
            try:
                done(job.result())
            except Exception as exc:
                self.status.configure(text=str(exc))
        self.win.after(40,poll)

    def refresh(self, page=0):
        self.revision += 1
        revision = self.revision
        self.page = page
        filters = {k:b.get() for k,b in self.filters.items() if b.get()!='全部'}
        filters.update(keyword=self.search.get().strip(),limit=self.page_size+1,offset=page*self.page_size)
        def show(rows):
            if revision != self.revision:
                return
            self.tree.delete(*self.tree.get_children())
            for row in rows[:self.page_size]:
                name=row['motion_id']
                if row['source']=='Human Everyday':
                    name += '  '+row['original_label'].split(' | ',1)[0]
                self.tree.insert('','end',iid=row['id'],values=(name,row['representation'],row['grade']))
            self.next.state(['!disabled' if len(rows)>self.page_size else 'disabled'])
            self.page_label.configure(text=f'第 {page+1} 页')
        self.run(lambda:self.catalog.search(**filters),show)

    def pick(self,_):
        selection = self.tree.selection()
        if selection:
            self.inspect(selection[0])

    def draft(self):
        return (self.grade.get(),self.rec.get(),tuple(c for c,v in self.cats.items() if v.get()),self.note.get())

    def sync_playback(self, row, previous):
        if self.selected is None or (self.selected['id']==previous and self.draft()==self.saved_form):
            if not self.selected or self.selected['id']!=row['id']:
                self.inspect(row['id'])

    def follow(self):
        if self.player.entry:
            self.inspect(clip_id(self.player.entry))

    def inspect(self,key):
        self.selected = None
        self.focus_button.state(['disabled'])
        try:
            row = self.catalog.get(key)
        except Exception as exc:
            self.status.configure(text=str(exc))
            return
        self.detail.configure(state='normal')
        self.detail.delete('1.0','end')
        if row:
            self.selected = row
            ev=row['evidence']
            if ev.get('review_frame') is not None:self.focus_button.state(['!disabled'])
            lines = [f"{row['source']}  ·  {row['representation']}  ·  {row['motion_id']}",
                     '\n'.join(' › '.join(p) for p in row['action_paths']),
                     ('物体  '+'、'.join(row['objects']) if row['objects'] else ''),
                     ev.get("action_detail"), ("已人工终审" if row["updated"] else "等待人工终审"), f"记录 ID  {key}", f"当前归档  {row['grade']}  ·  {row['semantic_status']}",
                     f"自动初评  {row['auto_grade']}  ·  建议 {row['auto_recommended_grade']}  ·  {'、'.join(row['auto_categories'])}",
                     (f"质量已单独核实  {row['verified_quality']}" if row['verified_quality'] else ''),
                     (' · '.join(filter(None,[ev.get('grading_mode'),ev.get('grading_scope')]))),
                     row['reason'],row['original_label'],row['container'],row['member'],
                     json.dumps(row['evidence'],ensure_ascii=False,indent=2)]
            self.detail.insert('end','\n\n'.join(str(s) for s in lines if s))
            self.grade.set(row['grade'])
            self.rec.set(row['recommended_grade'])
            self.note.set(row['human_note'] if row['updated'] else (row['reason'] if row['grade']==PENDING else ''))
            for cat,var in self.cats.items():
                var.set(cat in row['categories'])
        else:
            self.detail.insert('end','这条记录未收录于统一分类索引')
        self.detail.configure(state='disabled')
        self.saved_form = self.draft()

    def play(self):
        if self.selected:
            self.player.play_indexed(self.selected)

    def play_focus(self):
        if not self.selected:return
        frame=self.selected['evidence'].get('review_frame')
        if frame is None:return
        if not self.player.busy and self.player.entry and clip_id(self.player.entry)==self.selected['id']:
            self.player.pause()
            self.player.seek(frame)
        else:
            self.player.play_indexed(dict(self.selected,start_frame=frame))

    def save(self):
        if self.selected:
            key = self.selected['id']
            try:
                self.catalog.save(key,self.grade.get(),[c for c,v in self.cats.items() if v.get()],
                                  self.rec.get() if self.grade.get()==PENDING else self.grade.get(), self.note.get())
            except Exception as exc:
                self.status.configure(text=str(exc))
                return
            self.inspect(key)
            self.status.configure(text=f"已保存  {self.selected['motion_id']}  ·  {self.selected['grade']}")
            self.refresh(self.page)
            self.player.catalog_changed()

    def update_downloads(self):
        self.update_button.state(['disabled'])
        self.status.configure(text='正在核对新增文件并更新目录，可继续播放和终审。')
        def work():
            script=self.catalog.folder/'工具/更新动作目录.py'
            run=subprocess.run([sys.executable,str(script)],capture_output=True,text=True)
            lines=(run.stdout if run.returncode==0 else run.stderr).splitlines()
            return run.returncode,lines[-1] if lines else ''
        def done(result):
            self.update_button.state(['!disabled'])
            code,msg=result
            if code:
                self.status.configure(text='补录失败  '+msg)
                return
            self.refresh()
            if self.selected and self.draft()==self.saved_form:
                self.inspect(self.selected['id'])
            self.player.catalog_changed(new_snapshot=True)
            try:
                receipt=json.loads(msg)
                msg=f"新增 {receipt['new_records']} 条，更新轨迹 {receipt['added_parquets']} 份，更新视频 {receipt['added_videos']} 段。"
            except (ValueError,KeyError,TypeError):
                pass
            self.status.configure(text=msg)
        self.run(work,done)

    def export(self):
        self.export_button.state(['disabled'])
        self.status.configure(text='正在导出各等级、类别和来源的完整索引…')
        def work():
            try:
                return str(self.catalog.export())
            except Exception as exc:
                return str(exc)
        def done(message):
            self.export_button.state(['!disabled'])
            self.status.configure(text=message)
        self.run(work,done)

    def close(self):
        self.pool.shutdown(wait=False,cancel_futures=True)
        self.player.queue = None
        self.win.destroy()
