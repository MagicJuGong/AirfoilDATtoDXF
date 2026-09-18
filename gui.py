import os
import sys
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

from PIL import Image, ImageTk

from airfoil_to_dxf import convert_airfoil_dat, default_output_name, validate_conversion

FILE_TYPES = [
    ("翼型文件 (*.dat)", "*.dat"),
    ("翼型文件 (*.txt)", "*.txt"),
    ("所有文件 (*.*)", "*.*"),
]


class AirfoilConverterApp:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        root.title("翼型 DAT → DXF/JPG 转换器")
        root.geometry("820x760")
        root.minsize(760, 700)

        self.input_var = tk.StringVar()
        self.chord_var = tk.StringVar(value="100")
        self.outdir_var = tk.StringVar()
        self.jpg_var = tk.BooleanVar(value=True)
        self.truncate_mode = tk.StringVar(value="不截断")
        self.truncate_value = tk.StringVar(value="2")
        self.preview_img = None

        self._build_ui()

    def _build_ui(self) -> None:
        pad = {"padx": 10, "pady": 6}

        frm = ttk.Frame(self.root, padding=12)
        frm.pack(fill="both", expand=True)

        ttk.Label(frm, text="翼型 DAT → DXF/JPG 转换器", font=("", 13, "bold")).grid(
            row=0, column=0, columnspan=3, sticky="w", pady=(0, 10)
        )

        # 输入文件
        ttk.Label(frm, text="翼型文件 (.dat/.txt):").grid(row=1, column=0, sticky="w", **pad)
        ttk.Entry(frm, textvariable=self.input_var).grid(row=1, column=1, sticky="ew", **pad)
        ttk.Button(frm, text="浏览…", command=self._browse_input).grid(row=1, column=2, **pad)

        # 弦长
        ttk.Label(frm, text="弦长 (mm):").grid(row=2, column=0, sticky="w", **pad)
        ttk.Entry(frm, textvariable=self.chord_var, width=14).grid(row=2, column=1, sticky="w", **pad)

        ttk.Label(frm, text="尾部截断:").grid(row=3, column=0, sticky="nw", **pad)
        cut_frame = ttk.Frame(frm)
        cut_frame.grid(row=3, column=1, columnspan=2, sticky="ew", **pad)
        mode = ttk.Combobox(cut_frame, textvariable=self.truncate_mode, state="readonly",
                            values=("不截断", "按弦长百分比", "按固定高度"), width=16)
        mode.grid(row=0, column=0, sticky="w")
        mode.bind("<<ComboboxSelected>>", self._update_truncation)
        self.truncate_entry = ttk.Entry(cut_frame, textvariable=self.truncate_value, width=12)
        self.truncate_entry.grid(row=0, column=1, padx=8)
        self.truncate_unit = ttk.Label(cut_frame)
        self.truncate_unit.grid(row=0, column=2, sticky="w")
        self.truncate_help = ttk.Label(cut_frame, wraplength=530)
        self.truncate_help.grid(row=1, column=0, columnspan=3, sticky="w", pady=(6, 0))
        self._update_truncation()

        # 输出目录
        ttk.Label(frm, text="输出目录 (可选):").grid(row=4, column=0, sticky="w", **pad)
        ttk.Entry(frm, textvariable=self.outdir_var).grid(row=4, column=1, sticky="ew", **pad)
        ttk.Button(frm, text="浏览…", command=self._browse_outdir).grid(row=4, column=2, **pad)

        # JPG 开关
        ttk.Checkbutton(frm, text="同时生成 JPG 预览图", variable=self.jpg_var).grid(
            row=5, column=1, sticky="w", **pad
        )

        # 确认按钮
        ttk.Button(frm, text="确认输出", command=self._on_convert).grid(
            row=6, column=1, sticky="ew", pady=(12, 6)
        )

        # 日志区
        ttk.Label(frm, text="输出信息:").grid(row=7, column=0, sticky="nw", **pad)
        self.log = tk.Text(frm, height=6, state="disabled", wrap="word")
        self.log.grid(row=7, column=1, columnspan=2, sticky="nsew", **pad)

        # 预览图
        ttk.Label(frm, text="预览:").grid(row=8, column=0, sticky="nw", **pad)
        self.preview_label = tk.Label(
            frm,
            text="（转换后此处显示 JPG 预览图）",
            anchor="center",
            bg="white",
            relief="groove",
            bd=1,
        )
        self.preview_label.grid(row=8, column=1, columnspan=2, sticky="nsew", **pad)

        frm.columnconfigure(1, weight=1)
        frm.rowconfigure(7, weight=1)
        frm.rowconfigure(8, weight=3)

    def _update_truncation(self, event=None) -> None:
        mode = self.truncate_mode.get()
        self.truncate_entry.configure(state="disabled" if mode == "不截断" else "normal")
        self.truncate_unit.configure(text={"不截断": "", "按弦长百分比": "%", "按固定高度": "mm"}[mode])
        self.truncate_help.configure(text={
            "不截断": "保留完整翼型，按输入弦长输出。",
            "按弦长百分比": "从尾部切掉原弦长的指定百分比（0 ≤ 数值 < 100）。\n截断后等比例缩放到输入弦长，并闭合尾部。",
            "按固定高度": "输入最终图纸的尾部高度（上下表面的垂直间距）。\n自动反算截断位置，等比例缩放后同时满足输入弦长和尾部高度。",
        }[mode])

    def _browse_input(self) -> None:
        path = filedialog.askopenfilename(title="选择翼型文件", filetypes=FILE_TYPES)
        if path:
            self.input_var.set(path)

    def _browse_outdir(self) -> None:
        path = filedialog.askdirectory(title="选择输出目录")
        if path:
            self.outdir_var.set(path)

    def _log(self, msg: str) -> None:
        self.log.configure(state="normal")
        self.log.insert("end", msg + "\n")
        self.log.see("end")
        self.log.configure(state="disabled")

    def _clear_preview(self) -> None:
        self.preview_img = None
        self.preview_label.configure(image="", text="（转换后此处显示 JPG 预览图）")

    def _show_preview(self, jpg_path: Path) -> None:
        try:
            image = Image.open(jpg_path)
            image.thumbnail((660, 260), Image.LANCZOS)
            self.preview_img = ImageTk.PhotoImage(image)
            self.preview_label.configure(image=self.preview_img, text="")
        except Exception as exc:  # noqa: BLE001
            self._log(f"[预览加载失败] {exc}")
            self._clear_preview()

    def _on_convert(self) -> None:
        self._clear_preview()
        input_path = self.input_var.get().strip()
        if not input_path:
            messagebox.showwarning("提示", "请先选择翼型 .dat/.txt 文件")
            return
        if not Path(input_path).is_file():
            messagebox.showerror("错误", f"文件不存在:\n{input_path}")
            return

        try:
            chord = float(self.chord_var.get().strip())
        except ValueError:
            messagebox.showerror("错误", "弦长必须是数字")
            return
        truncate_percent = None
        truncate_height_mm = None
        try:
            if self.truncate_mode.get() == "按弦长百分比":
                truncate_percent = float(self.truncate_value.get().strip())
            elif self.truncate_mode.get() == "按固定高度":
                truncate_height_mm = float(self.truncate_value.get().strip())
        except ValueError:
            messagebox.showerror("错误", "截断数值必须是数字")
            return
        try:
            validate_conversion(chord, truncate_percent, truncate_height_mm)
        except ValueError as exc:
            messagebox.showerror("错误", str(exc))
            return

        out_dir = self.outdir_var.get().strip()
        if out_dir:
            if not Path(out_dir).is_dir():
                messagebox.showerror("错误", f"输出目录不存在:\n{out_dir}")
                return
            output_path = Path(out_dir) / default_output_name(
                Path(input_path), chord, truncate_percent, truncate_height_mm)
        else:
            output_path = None

        generate_jpg = self.jpg_var.get()

        try:
            dxf_path = convert_airfoil_dat(
                input_path, output_path, chord_mm=chord, generate_jpg=generate_jpg,
                truncate_percent=truncate_percent, truncate_height_mm=truncate_height_mm,
            )
        except Exception as exc:  # noqa: BLE001
            messagebox.showerror("转换失败", str(exc))
            self._log(f"[失败] {exc}")
            return

        self._log(f"[成功] {dxf_path}")
        if truncate_percent not in (None, 0) or truncate_height_mm is not None:
            self._log("[CAD 重绘] 完整原始坐标点（含尾部）已保存在 AIRFOIL_ORIGINAL_POINTS 图层，预览不显示。")
        if generate_jpg:
            jpg_path = dxf_path.with_suffix(".jpg")
            self._log(f"[成功] {jpg_path}")
            self._show_preview(jpg_path)
        else:
            self._clear_preview()

        lines = [f"DXF: {dxf_path}"]
        if generate_jpg:
            lines.append(f"JPG: {dxf_path.with_suffix('.jpg')}")
        messagebox.showinfo("输出成功", "转换成功！\n\n" + "\n".join(lines))


def _resource_path(relative: str) -> str:
    """Return the path to a bundled resource (works both frozen and from source)."""
    base = getattr(sys, "_MEIPASS", os.path.dirname(os.path.abspath(__file__)))
    return os.path.join(base, relative)


def _set_window_icon(root: tk.Tk) -> None:
    icon_path = _resource_path(os.path.join("icon", "app.ico"))
    if os.path.exists(icon_path):
        try:
            root.iconbitmap(icon_path)
        except tk.TclError:
            pass


def main() -> None:
    root = tk.Tk()
    _set_window_icon(root)
    AirfoilConverterApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
