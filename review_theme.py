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


def jump_dialog(parent, current, pages, on_jump, page_hint=None):
    """Present one-based page numbers while keeping the review index zero-based."""
    win = tk.Toplevel(parent)
    win.withdraw()
    win.title("跳页")
    win.transient(parent)
    win.resizable(False, False)
    card = panel(win)
    card.pack(fill="both", expand=True)
    header = heading(card, "跳至指定页")
    ttk.Label(header, text=f"当前第 {current+1} 页", style="Muted.TLabel").pack(side="right")
    body = ttk.Frame(card, padding=(16, 4, 16, 15))
    body.pack(fill="x")
    row = ttk.Frame(body)
    row.pack(fill="x")
    value = tk.StringVar(win, value=str(current+1))
    entry = ttk.Entry(row, width=9, justify="center", font=(MONO, 13), textvariable=value)
    entry.pack(side="left", fill="x", expand=True)
    ttk.Label(row, text=f" /  {pages} 页", style="Muted.TLabel").pack(side="left", padx=(10, 0))
    feedback = ttk.Label(body, width=37, wraplength=315, justify="left")
    feedback.pack(fill="x", pady=(8, 14))
    actions = ttk.Frame(body)
    actions.pack(fill="x")

    def target():
        digits = value.get().strip().lstrip("0")
        if digits.isdecimal() and len(digits) <= len(str(pages)):
            number = int(digits)
            if 1 <= number <= pages:
                return number - 1
        return None

    def update(*_):
        index = target()
        if index is None:
            feedback.configure(text=f"请输入 1 至 {pages} 之间的整数", foreground=RED)
        else:
            text = page_hint(index) if page_hint else f"前往第 {index+1} 页"
            feedback.configure(text=text, foreground=CYAN)

    def submit(event=None):
        index = target()
        if index is None:
            entry.focus_set()
            entry.selection_range(0, "end")
            return
        win.destroy()
        on_jump(index)

    ttk.Button(actions, text="跳转", style="Primary.TButton", command=submit).pack(side="right")
    ttk.Button(actions, text="取消", command=win.destroy).pack(side="right", padx=8)
    value.trace_add("write", update)
    update()
    entry.bind("<Return>", submit)
    entry.bind("<KP_Enter>", submit)
    win.bind("<Escape>", lambda _: win.destroy())
    win.update_idletasks()
    x = parent.winfo_rootx() + (parent.winfo_width()-win.winfo_reqwidth())//2
    y = parent.winfo_rooty() + (parent.winfo_height()-win.winfo_reqheight())//2
    win.geometry(f"+{max(0,x)}+{max(0,y)}")
    win.deiconify()
    win.wait_visibility()
    win.grab_set()
    entry.focus_set()
    entry.selection_range(0, "end")
