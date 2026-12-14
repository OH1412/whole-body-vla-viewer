"""Object-label illustrations and synchronized measured scene observations."""
from concurrent.futures import ThreadPoolExecutor
import re
import tkinter as tk
from tkinter import ttk

import cv2
import numpy as np
from PIL import Image, ImageTk

from review_data import Episode, FrameReader
import review_theme as ui

DEPTH, LIDAR = '第一视角深度', '激光点云'
FIELDS = {DEPTH:'observation.depth.egocentric', LIDAR:'observation.lidar'}


def sensor_image(reader, frame, mode):
    if mode == DEPTH:
        depth = reader.depth(frame)
        good = np.isfinite(depth) & (depth>0)
        if not np.any(good):
            return None
        lo,hi = np.percentile(depth[good][::8],(2,98))
        gray = np.zeros(depth.shape,np.uint8)
        gray[good] = np.clip(255*(hi-depth[good])/max(hi-lo,1e-6),0,255)
        rgb = cv2.applyColorMap(gray,cv2.COLORMAP_VIRIDIS)[:,:,::-1].copy()
        rgb[~good] = 0
        return Image.fromarray(rgb)
    value = reader.scalar(frame,FIELDS[LIDAR])
    if not value.is_valid or not len(value.values):
        return None
    rows = value.values
    widths = rows.value_lengths().to_numpy()
    if np.any(widths != 3):
        raise ValueError('点云坐标维数异常')
    points = rows.flatten().to_numpy(zero_copy_only=False).reshape(-1,3)
    points = points[np.isfinite(points).all(axis=1)]
    points = points[np.any(points!=0,axis=1)]
    if not len(points):
        return None
    x,y,z = points.T
    u,v = .866*x-.5*y,.32*x+.55*y-.77*z
    bounds = np.percentile([u,v],(1,99),axis=1)
    scale = min(600/max(np.ptp(bounds[:,0]),1.),440/max(np.ptp(bounds[:,1]),1.))
    px = np.rint(320+(u-bounds[:,0].mean())*scale).astype(int)
    py = np.rint(240+(v-bounds[:,1].mean())*scale).astype(int)
    valid = (px>=0)&(px<639)&(py>=0)&(py<479)
    low,high = np.percentile(z,(2,98))
    idx = np.clip((z-low)/max(high-low,1e-6)*255,0,255).astype('uint8')
    colors = cv2.applyColorMap(idx,cv2.COLORMAP_VIRIDIS).reshape(-1,3)[:,::-1]
    image = np.zeros((480,640,3),'uint8')
    for dx,dy in ((0,0),(1,0),(0,1),(1,1)):
        image[py[valid]+dy,px[valid]+dx] = colors[valid]
    return Image.fromarray(image)


def position_tracks(record):
    """Read explicit per-object XYZ vector channels in source coordinates."""
    fields = [field for field in record.fields if re.fullmatch(
        r'(?:(?:observation\.)?objects?(?:\.[^.]+)?\.(?:position|translation)|(?:obj|object)_(?:trans|translation|position))',
        field,re.I)]
    tracks = {}
    for field in fields:
        if isinstance(record,Episode):
            values = record.file.read(columns=[field])[field].to_pylist()
        elif hasattr(record,'obj'):
            values = record.obj[field]
        else:
            continue
        try:
            xyz = np.asarray([([np.nan]*3 if v is None else v) for v in values],dtype=float)
        except (TypeError,ValueError):
            continue
        if xyz.shape!=(record.frames,3):
            continue
        valid = np.isfinite(xyz).all(axis=1)
        # Fixed oblique projection for the whole track; breaks stay visible as gaps.
        uv = xyz @ np.array([[.866,.25],[0.,-.866],[.5,-.433]])
        if valid.any():
            low,high = uv[valid].min(axis=0),uv[valid].max(axis=0)
            scale = min(140/max(high[0]-low[0],1e-8),76/max(high[1]-low[1],1e-8))
            uv = (uv-(low+high)/2)*scale+(80,50)
        tracks[field] = (xyz,uv,valid)
    return tracks


def prop_icon(canvas, x, y, prop):
    """Only draw geometry for familiar object names. Other descriptors keep their label."""
    name = prop.lower()
    ink, fill = '#95d4dd', '#305367'
    def poly(*coords):
        canvas.create_polygon(*[n+(x if i%2==0 else y) for i,n in enumerate(coords)],
                              fill=fill,outline=ink,width=2)
    def line(*coords):
        canvas.create_line(*[n+(x if i%2==0 else y) for i,n in enumerate(coords)],fill=ink,width=3)
    if 'box' in name or 'crate' in name or name.startswith('cube'):
        poly(-22,-9,0,-20,22,-9,0,2)
        poly(-22,-9,0,2,0,23,-22,11)
        poly(0,2,22,-9,22,11,0,23)
    elif name in ('cup','mug','bowl','wineglass') or name.startswith('cylinder'):
        poly(-17,-12,17,-12,12,17,-11,17)
        canvas.create_oval(x-17,y-17,x+17,y-7,fill=fill,outline=ink,width=2)
        if name=='mug':
            canvas.create_arc(x+9,y-11,x+25,y+9,start=265,extent=190,style='arc',outline=ink,width=2)
    elif name.startswith(('torus','sphere')) or name in ('apple','button'):
        canvas.create_oval(x-17,y-17,x+17,y+17,fill=fill,outline=ink,width=2)
        if name.startswith('torus'):
            canvas.create_oval(x-8,y-8,x+8,y+8,fill=ui.INPUT,outline=ink,width=2)
    elif name.startswith('pyramid'):
        poly(0,-22,-22,13,3,20)
        poly(0,-22,3,20,21,11)
    elif name in ('bottle','waterbottle'):
        poly(-6,-22,6,-22,6,-12,13,-5,13,20,-13,20,-13,-5,-6,-12)
    elif 'chair' in name or 'table' in name or 'bench' in name:
        poly(-22,0,0,-10,22,-1,0,10)
        for a,b in ((-21,0),(0,9),(21,-1)):
            line(a,b,a,b+15)
        if 'chair' in name:
            poly(-22,-2,0,-12,0,-30,-22,-20)
    elif any(k in name for k in ('door','wall','fridge','cupboard','phone','shelves')):
        poly(-14,-20,14,-24,14,17,-14,22)
        if 'door' in name:
            line(6,0,11,-1)
        if 'shelves' in name:
            for dy in (-10,2,13):
                line(-13,dy+4,13,dy)
    else:
        canvas.create_oval(x-15,y-15,x+15,y+15,outline=ink,dash=(3,4))
        canvas.create_text(x,y,text='?',fill=ink,font=(ui.MONO,13))


class ObjectPanel:
    def __init__(self, parent, transport):
        self.box = ttk.Frame(parent,padding=(12,3))
        self.transport = transport
        self.canvas = tk.Canvas(self.box,height=100,width=210,bg=ui.INPUT,highlightthickness=0)
        self.canvas.pack(side='left')
        info = ttk.Frame(self.box,padding=(12,0))
        info.pack(side='left',fill='both',expand=True)
        self.title = ttk.Label(info,foreground=ui.CYAN)
        self.title.pack(anchor='w')
        self.body = ttk.Label(info,style='Muted.TLabel',wraplength=370)
        self.body.pack(anchor='w')
        self.mode = ttk.Combobox(info,state='readonly',width=16)
        self.mode.bind('<<ComboboxSelected>>',lambda _:self.update(self.frame))
        self.pool = ThreadPoolExecutor(max_workers=1)
        self.reader = self.record = self.future = self.wanted = self.shown = None
        self.generation = 0
        self.frame = 0

    def reset(self, record=None):
        self.generation += 1
        self.record,self.reader,self.wanted,self.shown = record,None,None,None
        self.canvas.delete('all')
        self.box.pack_forget()
        self.mode.pack_forget()
        note = getattr(record,'note',None)
        props = note.props if note else ()
        self.tracks = getattr(record,'object_tracks',{})
        self.modes_active = False
        if self.tracks:
            self.box.pack(before=self.transport,fill='x')
            self.title.configure(text='实测物体位置 · 原坐标系投影')
            self.canvas.configure(width=160)
            modes = list(self.tracks)
            if isinstance(record,Episode):
                modes.extend(k for k,field in FIELDS.items() if field in record.fields)
            self.mode.configure(values=modes)
            self.mode.current(0)
            self.mode.pack(anchor='w')
            self.modes_active = True
        elif props:
            self.box.pack(before=self.transport,fill='x')
            self.title.configure(text='道具标注示意')
            origin = 'GRAB 文件名' if note.title.startswith('GRAB') else 'content_props'
            self.body.configure(text=' · '.join(props)+f'\n名称来自 {origin}。示意图仅用于辨认道具。')
            # Tile long lists and keep all labels visible in the adjacent text.
            self.canvas.configure(width=min(310,max(90,len(props)*60)))
            count = min(5,len(props))
            for i,prop in enumerate(props[:count]):
                prop_icon(self.canvas,(i+.5)*min(310,max(90,len(props)*60))/count,48,prop)
        elif isinstance(record,Episode):
            modes = [mode for mode,field in FIELDS.items() if field in record.fields]
            if modes:
                self.box.pack(before=self.transport,fill='x')
                self.title.configure(text='实测交互场景')
                self.body.configure(text='')
                self.canvas.configure(width=160)
                self.mode.configure(values=modes)
                self.mode.current(0)
                self.mode.pack(anchor='w')
        self.modes_active = bool(self.mode.winfo_manager())

    def update(self, frame):
        self.frame = frame
        if not getattr(self,'modes_active',False):
            return
        key = (self.generation,self.mode.get(),frame)
        if key[1] in self.tracks:
            if key==self.shown:
                return
            self.wanted = None
            self.shown = key
            xyz,uv,valid = self.tracks[key[1]]
            self.canvas.delete('all')
            for i in range(max(1,frame-90),frame+1):
                if valid[i-1] and valid[i]:
                    self.canvas.create_line(*uv[i-1],*uv[i],fill=ui.CYAN,width=2)
            if valid[frame]:
                x,y = uv[frame]
                self.canvas.create_oval(x-4,y-4,x+4,y+4,fill=ui.LIME)
                label = ', '.join(f'{n:.3g}' for n in xyz[frame])
            else:
                label = '无有效位置'
            self.body.configure(text=f'{key[1]} · 帧 {frame+1} · {label}')
            return
        if key != self.wanted:
            self.wanted = key
            if self.shown and (self.shown[:2]!=key[:2] or abs(self.shown[2]-frame)>self.record.fps*.4):
                self.canvas.delete('all')
                self.body.configure(text='读取当前帧…')
            if self.future is None:
                self.request()

    def request(self):
        key = self.wanted
        gen,mode,frame = key
        path,reader = self.record.path,self.reader
        def load():
            current = reader or FrameReader(path)
            return current,sensor_image(current,frame,mode)
        future = self.future = self.pool.submit(load)
        def poll():
            if not future.done():
                self.box.after(24,poll)
                return
            self.future = None
            if gen==self.generation:
                try:
                    self.reader,picture = future.result()
                    if self.wanted==key or (self.wanted and self.wanted[:2]==key[:2] and
                                              abs(self.wanted[2]-frame)<=self.record.fps*.4):
                        self.canvas.delete('all')
                        if picture is not None:
                            picture.thumbnail((160,100),Image.Resampling.BILINEAR)
                            self.photo = ImageTk.PhotoImage(picture)
                            self.canvas.create_image(80,50,image=self.photo)
                        self.body.configure(text=f'{mode} · 帧 {frame+1}' +
                                            (' · 未标注物体实例' if picture is not None else ' · 无有效观测'))
                        self.shown = key
                except Exception as exc:
                    self.canvas.delete('all')
                    self.body.configure(text=f'帧 {frame+1} · {exc}')
            if self.wanted and self.wanted!=key:
                self.request()
        self.box.after(10,poll)

    def close(self):
        self.pool.shutdown(wait=False,cancel_futures=True)
