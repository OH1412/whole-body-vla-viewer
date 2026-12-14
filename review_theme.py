"""Desktop styles from the data assistant's dark workbench palette."""
import tkinter as tk
from tkinter import font as tkfont, ttk

PAGE, PANEL, INPUT = "#050916", "#0b1426", "#070e1b"
LINE, HOVER = "#33485d", "#172b43"
TEXT, MUTED, CYAN, LIME, RED = "#eff4ff", "#a3b1cc", "#77edff", "#d8ff27", "#ff8e9a"
FONT = "Noto Sans CJK SC"
MONO = "DejaVu Sans Mono"


def install(root):
    global FONT, MONO
    families = set(tkfont.families(root))
    candidates = ("Noto Sans CJK SC", "Source Han Sans SC", "WenQuanYi Micro Hei",
                  "Microsoft YaHei", "PingFang SC")
    FONT = next((family for family in candidates if family in families),
                tkfont.nametofont("TkDefaultFont", root=root).actual("family"))
    MONO = ("DejaVu Sans Mono" if "DejaVu Sans Mono" in families
            else tkfont.nametofont("TkFixedFont", root=root).actual("family"))
    style = ttk.Style(root)
    style.theme_use("clam")
    root.configure(bg=PAGE)
    # A global *Font also overrides the heading and timecode styles below.
    root.option_add("*TEntry.font", (FONT, 10))
    root.option_add("*TCombobox.font", (FONT, 10))
    root.option_add("*TCombobox*Listbox.font", (FONT, 10))
    root.option_add("*Toplevel.background", PAGE)
    root.option_add("*TCombobox*Listbox.background", INPUT)
    root.option_add("*TCombobox*Listbox.foreground", TEXT)
    root.option_add("*TCombobox*Listbox.selectBackground", HOVER)
    style.configure(".", background=PANEL, foreground=TEXT, font=(FONT,10),
                    bordercolor=LINE, lightcolor=PANEL, darkcolor=PANEL,
                    focuscolor=CYAN, troughcolor=INPUT)
    style.configure("TFrame",background=PANEL)
    style.configure("TLabel",background=PANEL)
    style.configure("Muted.TLabel",foreground=MUTED)
    style.configure("Heading.TLabel",font=(FONT,12,"bold"))
    style.configure("Title.TLabel",font=(FONT,15,"bold"))
    style.configure("Readout.TLabel",foreground=CYAN,font=(MONO,11))
    for kind,bg,fg,active in [
        ("TButton",PANEL,TEXT,HOVER),("Primary.TButton",LIME,INPUT,"#e7ff77"),
        ("Active.TButton",HOVER,CYAN,"#25405a"),("Danger.TButton",PANEL,RED,"#412331")]:
        style.configure(kind,background=bg,foreground=fg,borderwidth=1,relief="flat",
                        bordercolor=bg if kind=="Primary.TButton" else LINE,
                        lightcolor=bg,darkcolor=bg,padding=(11,6),anchor="center")
        style.map(kind,background=[("active",active)],foreground=[("disabled","#66748b")],
                  bordercolor=[("focus",CYAN),("active",CYAN)])
    for kind in ("TCombobox","TEntry"):
        style.configure(kind,fieldbackground=INPUT,foreground=TEXT,arrowcolor=CYAN,
                        insertcolor=TEXT,padding=5)
        style.map(kind,fieldbackground=[("readonly",INPUT)],foreground=[("readonly",TEXT)])
    style.configure("Treeview",fieldbackground=INPUT,background=INPUT,foreground=TEXT,
                    rowheight=32,borderwidth=0)
    style.map("Treeview",background=[("selected",HOVER)],foreground=[("selected",CYAN)])
    style.configure("TScrollbar",background=LINE,arrowsize=11)


def panel(parent):
    return tk.Frame(parent,bg=PANEL,highlightthickness=1,highlightbackground=LINE,bd=0)


def heading(parent,title):
    row = ttk.Frame(parent,padding=(14,10))
    row.pack(fill="x")
    tk.Frame(row,bg=CYAN,width=3,height=15).pack(side="left",padx=(0,9))
    ttk.Label(row,text=title,style="Heading.TLabel").pack(side="left")
    return row
