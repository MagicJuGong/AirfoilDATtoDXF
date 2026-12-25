import os
import sys
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

from PIL import Image, ImageTk

from airfoil_curves import (
    FIT_METHOD_LABELS,
    FIT_METHOD_POINT_CLOUD,
    FIT_METHOD_THROUGH_POINTS,
    TANGENT_DIRECTION_BOTH,
    TANGENT_DIRECTION_LABELS,
    TANGENT_DIRECTION_UP,
    TANGENT_UNIT_LABELS,
    TANGENT_UNIT_PERCENT,
    resolve_tangent_length,
)
from airfoil_to_dxf import (
    convert_airfoil_dat_detailed,
    default_output_name,
    read_airfoil_name,
    validate_conversion,
)

FILE_TYPES = [
    ("翼型文件 (*.dat)", "*.dat"),
    ("翼型文件 (*.txt)", "*.txt"),
    ("所有文件 (*.*)", "*.*"),
]

FIT_METHOD_CHOICES = {
    "点云拟合（前缘 G2/G3 约束）": FIT_METHOD_POINT_CLOUD,
    "强制通过点": FIT_METHOD_THROUGH_POINTS,
}
TANGENT_UNIT_CHOICES = {label: code for code, label in TANGENT_UNIT_LABELS.items()}
TANGENT_DIRECTION_CHOICES = {
    label: code for code, label in TANGENT_DIRECTION_LABELS.items()
}


class AirfoilConverterApp:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        root.title("翼型 DAT → DXF/JPG 转换器")
        root.geometry("1000x1200")
        root.minsize(900, 1000)

        self.input_var = tk.StringVar()
        self.airfoil_name_var = tk.StringVar(value="翼型名称：未选择文件")
        self.chord_var = tk.StringVar(value="100")
        self.outdir_var = tk.StringVar()
        self.jpg_var = tk.BooleanVar(value=True)
        self.truncate_mode = tk.StringVar(value="按弦长百分比")
        self.truncate_value = tk.StringVar(value="1")
        self.fit_method_var = tk.StringVar(value="点云拟合（前缘 G2/G3 约束）")
        self.deviation_mm_var = tk.StringVar(value="-- mm")
        self.deviation_percent_var = tk.StringVar(value="-- %")
        self.leading_edge_var = tk.StringVar(value="前缘约束检验：转换后显示")
        self.le_circle_var = tk.BooleanVar(value=False)
        self.le_tangent_var = tk.BooleanVar(value=False)
        self.tangent_length_var = tk.StringVar(value="10")
        self.tangent_unit_var = tk.StringVar(value=TANGENT_UNIT_LABELS[TANGENT_UNIT_PERCENT])
        self.tangent_direction_var = tk.StringVar(
            value=TANGENT_DIRECTION_LABELS[TANGENT_DIRECTION_UP])
        self.section_markers_var = tk.BooleanVar(value=False)
        self.circle_metric_var = tk.StringVar(value="前缘切圆直径: -- mm / -- %")
        self.tangent_metric_var = tk.StringVar(value="前缘切线长度: -- mm / -- %")
        self.camber_metric_var = tk.StringVar(value="最大弯度: -- mm / -- %（位置 x = -- mm / -- %）")
        self.thickness_metric_var = tk.StringVar(value="最大厚度: -- mm / -- %（位置 x = -- mm / -- %）")
        self.preview_img = None

        self.input_var.trace_add("write", self._update_airfoil_name)
        self._build_ui()

    def _build_ui(self) -> None:
        pad = {"padx": 10, "pady": 6}

        frm = ttk.Frame(self.root, padding=12)
        frm.pack(fill="both", expand=True)

        # 顶部：翼型名称 → 翼型预览 → 拟合偏差与几何指标
        self.name_label = ttk.Label(
            frm, textvariable=self.airfoil_name_var,
            font=("", 15, "bold"), foreground="#16426f",
        )
        self.name_label.grid(row=0, column=0, columnspan=3, sticky="w",
                             padx=10, pady=(0, 6))

        preview_shell = tk.Frame(
            frm, width=740, height=320, bg="white",
            highlightbackground="#8aa0b8", highlightthickness=1,
        )
        self.preview_shell = preview_shell
        preview_shell.grid(row=1, column=0, columnspan=3, pady=(0, 8))
        preview_shell.grid_propagate(False)
        preview_shell.pack_propagate(False)
        self.preview_label = tk.Label(
            preview_shell,
            text="（转换后此处显示 JPG 预览图）",
            anchor="center",
            bg="white",
        )
        self.preview_label.pack(fill="both", expand=True)

        # 分隔线以下为输入设置；确认按钮和输出日志放在最底部。
        ttk.Separator(frm, orient="horizontal").grid(
            row=3, column=0, columnspan=3, sticky="ew", padx=10, pady=(2, 6))

        # 输入文件
        ttk.Label(frm, text="翼型文件 (.dat/.txt):").grid(row=4, column=0, sticky="w", **pad)
        ttk.Entry(frm, textvariable=self.input_var).grid(row=4, column=1, sticky="ew", **pad)
        ttk.Button(frm, text="浏览…", command=self._browse_input).grid(row=4, column=2, **pad)

        # 弦长
        ttk.Label(frm, text="弦长 (mm):").grid(row=5, column=0, sticky="w", **pad)
        ttk.Entry(frm, textvariable=self.chord_var, width=14).grid(row=5, column=1, sticky="w", **pad)

        ttk.Label(frm, text="尾部截断:").grid(row=6, column=0, sticky="nw", **pad)
        cut_frame = ttk.Frame(frm)
        cut_frame.grid(row=6, column=1, columnspan=2, sticky="ew", **pad)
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

        # 建线方式
        ttk.Label(frm, text="建线方式:").grid(row=7, column=0, sticky="nw", **pad)
        method_frame = ttk.Frame(frm)
        method_frame.grid(row=7, column=1, columnspan=2, sticky="ew", **pad)
        self.method_box = ttk.Combobox(
            method_frame, textvariable=self.fit_method_var, state="readonly",
            values=tuple(FIT_METHOD_CHOICES), width=30,
        )
        self.method_box.grid(row=0, column=0, sticky="w")
        self.method_box.bind("<<ComboboxSelected>>", self._update_fit_method_help)
        self.method_help = ttk.Label(method_frame, wraplength=590)
        self.method_help.grid(row=1, column=0, sticky="w", pady=(5, 0))
        self._update_fit_method_help()

        # 输出目录
        ttk.Label(frm, text="输出目录 (可选):").grid(row=8, column=0, sticky="w", **pad)
        ttk.Entry(frm, textvariable=self.outdir_var).grid(row=8, column=1, sticky="ew", **pad)
        ttk.Button(frm, text="浏览…", command=self._browse_outdir).grid(row=8, column=2, **pad)

        # 可选的 CAD / 预览叠加显示
        display_frame = ttk.LabelFrame(frm, text=" 可选几何显示（DXF 与 JPG） ")
        display_frame.grid(row=9, column=0, columnspan=3, sticky="ew",
                           padx=10, pady=(4, 4))
        display_frame.columnconfigure(1, weight=1)
        ttk.Checkbutton(
            display_frame, text="在前缘用虚线绘制切圆及直径标注",
            variable=self.le_circle_var,
        ).grid(row=0, column=0, columnspan=2, sticky="w", padx=12, pady=(6, 2))
        ttk.Checkbutton(
            display_frame, text="绘制中弧线及最大厚度位置标记",
            variable=self.section_markers_var,
        ).grid(row=1, column=0, columnspan=2, sticky="w", padx=12, pady=2)
        ttk.Checkbutton(
            display_frame, text="绘制前缘切线方向线，长度",
            variable=self.le_tangent_var, command=self._update_overlay_controls,
        ).grid(row=2, column=0, sticky="w", padx=12, pady=(2, 0))
        tangent_inputs = ttk.Frame(display_frame)
        tangent_inputs.grid(row=2, column=1, sticky="w", padx=(12, 8), pady=(2, 0))
        self.tangent_entry = ttk.Entry(
            tangent_inputs, textvariable=self.tangent_length_var, width=10)
        self.tangent_entry.grid(row=0, column=0)
        self.tangent_unit_box = ttk.Combobox(
            tangent_inputs, textvariable=self.tangent_unit_var, state="readonly",
            values=tuple(TANGENT_UNIT_CHOICES), width=15,
        )
        self.tangent_unit_box.grid(row=0, column=1, padx=(8, 0))
        ttk.Label(tangent_inputs, text="方向:").grid(row=0, column=2, padx=(10, 4))
        self.tangent_direction_box = ttk.Combobox(
            tangent_inputs, textvariable=self.tangent_direction_var, state="readonly",
            values=tuple(TANGENT_DIRECTION_CHOICES), width=9,
        )
        self.tangent_direction_box.grid(row=0, column=3)
        ttk.Label(
            display_frame,
            text="方向可选朝上、朝下或上下同时；长度默认 10% 弦长，可输入毫米或弦长百分比。"
                 "上下同时时，上、下两条方向线各使用该长度。",
            wraplength=790,
        ).grid(row=3, column=0, columnspan=2, sticky="w", padx=12, pady=(4, 8))
        self._update_overlay_controls()

        # JPG 开关
        ttk.Checkbutton(frm, text="同时生成 JPG 预览图", variable=self.jpg_var).grid(
            row=10, column=1, sticky="w", **pad
        )

        # 确认按钮
        self.confirm_button = ttk.Button(frm, text="确认输出", command=self._on_convert)
        self.confirm_button.grid(row=11, column=1, sticky="ew", pady=(8, 6))

        # 拟合偏差、几何指标与连续性结果
        result_frame = ttk.LabelFrame(frm, text=" 拟合偏差与几何指标 ")
        self.result_frame = result_frame
        result_frame.grid(row=2, column=0, columnspan=3, sticky="ew",
                          padx=10, pady=(8, 4))
        result_frame.columnconfigure(5, weight=1)
        ttk.Label(result_frame, text="最大偏差绝对值:").grid(
            row=0, column=0, sticky="w", padx=(12, 6), pady=(8, 2))
        ttk.Label(result_frame, textvariable=self.deviation_mm_var,
                  font=("", 14, "bold"), foreground="#1353a4").grid(
            row=0, column=1, sticky="w", padx=(0, 22), pady=(8, 2))
        ttk.Label(result_frame, text="相对弦长:").grid(
            row=0, column=2, sticky="w", padx=(8, 6), pady=(8, 2))
        ttk.Label(result_frame, textvariable=self.deviation_percent_var,
                  font=("", 14, "bold"), foreground="#1353a4").grid(
            row=0, column=3, sticky="w", padx=(0, 12), pady=(8, 2))
        ttk.Label(result_frame, textvariable=self.leading_edge_var,
                  wraplength=790).grid(
            row=1, column=0, columnspan=6, sticky="w", padx=12, pady=(2, 4))
        ttk.Separator(result_frame, orient="horizontal").grid(
            row=2, column=0, columnspan=6, sticky="ew", padx=12, pady=(2, 4))
        ttk.Label(result_frame, textvariable=self.circle_metric_var,
                  foreground="#8a4d00").grid(
            row=3, column=0, columnspan=6, sticky="w", padx=12, pady=1)
        ttk.Label(result_frame, textvariable=self.tangent_metric_var,
                  foreground="#006b78").grid(
            row=4, column=0, columnspan=6, sticky="w", padx=12, pady=1)
        ttk.Label(result_frame, textvariable=self.camber_metric_var,
                  font=("", 10, "bold")).grid(
            row=5, column=0, columnspan=6, sticky="w", padx=12, pady=(3, 1))
        ttk.Label(result_frame, textvariable=self.thickness_metric_var,
                  font=("", 10, "bold")).grid(
            row=6, column=0, columnspan=6, sticky="w", padx=12, pady=(1, 8))

        # 日志区
        ttk.Label(frm, text="输出信息:").grid(row=12, column=0, sticky="nw", **pad)
        self.log = tk.Text(frm, height=5, state="disabled", wrap="word")
        self.log.grid(row=12, column=1, columnspan=2, sticky="nsew", **pad)

        frm.columnconfigure(1, weight=1)
        frm.rowconfigure(12, weight=1)

    def _update_airfoil_name(self, *_args) -> None:
        raw_path = self.input_var.get().strip()
        if not raw_path:
            self.airfoil_name_var.set("翼型名称：未选择文件")
            return
        path = Path(raw_path)
        name = path.stem
        if path.is_file():
            try:
                name = read_airfoil_name(path)
            except (OSError, UnicodeError):
                name = path.stem
        self.airfoil_name_var.set(f"翼型名称：{name}")

    def _update_truncation(self, event=None) -> None:
        mode = self.truncate_mode.get()
        self.truncate_entry.configure(state="disabled" if mode == "不截断" else "normal")
        self.truncate_unit.configure(text={"不截断": "", "按弦长百分比": "%", "按固定高度": "mm"}[mode])
        self.truncate_help.configure(text={
            "不截断": "保留完整翼型，按输入弦长输出。",
            "按弦长百分比": "从尾部切掉原弦长的指定百分比（0 ≤ 数值 < 100）。\n截断后等比例缩放到输入弦长，并闭合尾部。",
            "按固定高度": "输入最终图纸的尾部高度（上下表面的垂直间距）。\n自动反算截断位置，等比例缩放后同时满足输入弦长和尾部高度。",
        }[mode])

    def _update_fit_method_help(self, event=None) -> None:
        method = FIT_METHOD_CHOICES.get(self.fit_method_var.get(), FIT_METHOD_POINT_CLOUD)
        self.method_help.configure(text={
            FIT_METHOD_POINT_CLOUD:
                "五阶 B 样条拟合：上下表面在前缘共用曲率系数，达到 G2 曲率连续；"
                "G3 不连续量最小（构造为 0）；前缘切线与水平弦线成 90°。",
            FIT_METHOD_THROUGH_POINTS:
                "自然三次样条强制通过每个采样点，前缘切线仍为竖直；"
                "该模式不强制上下表面等曲率，偏差应为 0。",
        }[method])

    def _update_overlay_controls(self) -> None:
        enabled = bool(self.le_tangent_var.get())
        self.tangent_entry.configure(state="normal" if enabled else "disabled")
        self.tangent_unit_box.configure(state="readonly" if enabled else "disabled")
        self.tangent_direction_box.configure(state="readonly" if enabled else "disabled")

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
            image.thumbnail((720, 300), Image.LANCZOS)
            self.preview_img = ImageTk.PhotoImage(image)
            self.preview_label.configure(image=self.preview_img, text="")
        except Exception as exc:  # noqa: BLE001
            self._log(f"[预览加载失败] {exc}")
            self._clear_preview()

    def _on_convert(self) -> None:
        self._clear_preview()
        self.deviation_mm_var.set("-- mm")
        self.deviation_percent_var.set("-- %")
        self.leading_edge_var.set("前缘约束检验：正在计算…")
        self.circle_metric_var.set("前缘切圆直径: -- mm / -- %")
        self.tangent_metric_var.set("前缘切线长度: -- mm / -- %")
        self.camber_metric_var.set("最大弯度: -- mm / -- %（位置 x = -- mm / -- %）")
        self.thickness_metric_var.set("最大厚度: -- mm / -- %（位置 x = -- mm / -- %）")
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
        fit_method = FIT_METHOD_CHOICES[self.fit_method_var.get()]
        if out_dir:
            if not Path(out_dir).is_dir():
                messagebox.showerror("错误", f"输出目录不存在:\n{out_dir}")
                return
            output_path = Path(out_dir) / default_output_name(
                Path(input_path), chord, truncate_percent, truncate_height_mm, fit_method)
        else:
            output_path = None

        generate_jpg = self.jpg_var.get()
        include_le_circle = bool(self.le_circle_var.get())
        include_le_tangent = bool(self.le_tangent_var.get())
        include_section_markers = bool(self.section_markers_var.get())
        tangent_value = 10.0
        tangent_unit = TANGENT_UNIT_PERCENT
        tangent_direction = TANGENT_DIRECTION_UP
        if include_le_tangent:
            try:
                tangent_value = float(self.tangent_length_var.get().strip())
            except ValueError:
                messagebox.showerror("错误", "切线长度必须是数字")
                self.leading_edge_var.set("前缘约束检验：切线长度输入无效")
                return
            tangent_unit = TANGENT_UNIT_CHOICES.get(
                self.tangent_unit_var.get(), TANGENT_UNIT_PERCENT)
            tangent_direction = TANGENT_DIRECTION_CHOICES.get(
                self.tangent_direction_var.get(), TANGENT_DIRECTION_UP)
        try:
            resolved_tangent = resolve_tangent_length(tangent_value, tangent_unit, chord)
        except ValueError as exc:
            messagebox.showerror("错误", str(exc))
            self.leading_edge_var.set("前缘约束检验：切线长度输入无效")
            return

        try:
            result = convert_airfoil_dat_detailed(
                input_path, output_path, chord_mm=chord, generate_jpg=generate_jpg,
                truncate_percent=truncate_percent, truncate_height_mm=truncate_height_mm,
                fit_method=fit_method,
                include_le_circle=include_le_circle,
                include_le_tangent=include_le_tangent,
                tangent_length_value=tangent_value,
                tangent_length_unit=tangent_unit,
                tangent_direction=tangent_direction,
                include_section_markers=include_section_markers,
            )
        except Exception as exc:  # noqa: BLE001
            messagebox.showerror("转换失败", str(exc))
            self._log(f"[失败] {exc}")
            self.leading_edge_var.set("前缘约束检验：转换失败")
            return

        dxf_path = result.dxf_path
        fitted = result.fitting
        deviation_mm = fitted.max_abs_deviation_mm
        deviation_percent = fitted.max_abs_deviation_percent
        self.deviation_mm_var.set(f"{deviation_mm:.6f} mm")
        self.deviation_percent_var.set(f"{deviation_percent:.6f} %")
        leading = fitted.leading_edge
        section = fitted.section
        if fitted.method == FIT_METHOD_POINT_CLOUD:
            self.leading_edge_var.set(
                f"前缘：上/下表面切线 {leading.upper_tangent_angle_deg:.6f}° / "
                f"{leading.lower_tangent_angle_deg:.6f}°（垂直于水平弦线） · "
                f"G2 曲率跳变 {leading.g2_curvature_jump_per_mm:.2e} /mm · "
                f"G3 曲率导数跳变 {leading.g3_curvature_derivative_jump_per_mm2:.2e} /mm²"
                "（由构造最小化）"
            )
        else:
            self.leading_edge_var.set(
                f"前缘：上/下表面切线 {leading.upper_tangent_angle_deg:.6f}° / "
                f"{leading.lower_tangent_angle_deg:.6f}°（垂直于水平弦线） · "
                "强制通过点模式不强制 G2/G3"
            )

        if leading.osculating_diameter_mm is not None:
            source = ("上下表面共同曲率"
                      if fitted.method == FIT_METHOD_POINT_CLOUD else "上表面曲率")
            circle_state = "已绘制虚线" if include_le_circle else "未绘制"
            self.circle_metric_var.set(
                f"前缘切圆直径（{source}）: "
                f"{leading.osculating_diameter_mm:.6f} mm / "
                f"{leading.osculating_diameter_percent:.6f} %（{circle_state}）")
        else:
            self.circle_metric_var.set("前缘切圆直径: 前缘曲率退化，无法定义")
        tangent_state = "已绘制" if include_le_tangent else "未绘制"
        tangent_direction_label = TANGENT_DIRECTION_LABELS[tangent_direction]
        if tangent_direction == TANGENT_DIRECTION_BOTH:
            tangent_direction_label += "，每条"
        self.tangent_metric_var.set(
            f"前缘切线长度（{tangent_direction_label}）: "
            f"{resolved_tangent.length_mm:.6f} mm / "
            f"{resolved_tangent.length_percent:.6f} %（{tangent_state}）")
        self.camber_metric_var.set(
            f"最大弯度: {section.max_camber_mm:.6f} mm / "
            f"{section.max_camber_percent:.6f} %（位置 x = "
            f"{section.max_camber_position_mm:.6f} mm / "
            f"{section.max_camber_position_percent:.6f} %）")
        self.thickness_metric_var.set(
            f"最大厚度: {section.max_thickness_mm:.6f} mm / "
            f"{section.max_thickness_percent:.6f} %（位置 x = "
            f"{section.max_thickness_position_mm:.6f} mm / "
            f"{section.max_thickness_position_percent:.6f} %）")

        self._log(f"[成功] {dxf_path}")
        self._log(f"[建线] {FIT_METHOD_LABELS[fitted.method]}")
        self._log(f"[偏差] 最大绝对值 {deviation_mm:.6f} mm；相对弦长 {deviation_percent:.6f}%")
        self._log(f"[弯度] 最大弯度 {section.max_camber_mm:.6f} mm / "
                  f"{section.max_camber_percent:.6f}%；位置 x = "
                  f"{section.max_camber_position_mm:.6f} mm / "
                  f"{section.max_camber_position_percent:.6f}%")
        self._log(f"[厚度] 最大厚度 {section.max_thickness_mm:.6f} mm / "
                  f"{section.max_thickness_percent:.6f}%；位置 x = "
                  f"{section.max_thickness_position_mm:.6f} mm / "
                  f"{section.max_thickness_position_percent:.6f}%")
        if leading.osculating_diameter_mm is not None:
            self._log(f"[切圆] 直径 {leading.osculating_diameter_mm:.6f} mm / "
                      f"{leading.osculating_diameter_percent:.6f}%；"
                      f"{'虚线已绘制（AIRFOIL_LE_CIRCLE）' if include_le_circle else '未勾选绘制'}")
        if include_le_tangent:
            self._log(f"[切线] {tangent_direction_label}切线长度 "
                      f"{resolved_tangent.length_mm:.6f} mm / "
                      f"{resolved_tangent.length_percent:.6f}%；已绘制（AIRFOIL_LE_TANGENT）")
        if include_section_markers:
            self._log("[几何标记] 中弧线 AIRFOIL_CAMBER_LINE；最大厚度位置 AIRFOIL_MAX_THICKNESS。")
        self._log(f"[报告] {result.report_path}")
        if truncate_percent not in (None, 0) or truncate_height_mm is not None:
            self._log("[CAD 重绘] 完整原始坐标点（含尾部）已保存在 AIRFOIL_ORIGINAL_POINTS 图层，预览不显示。")
        if generate_jpg:
            jpg_path = dxf_path.with_suffix(".jpg")
            self._log(f"[成功] {jpg_path}")
            self._show_preview(jpg_path)
        else:
            self._clear_preview()

        lines = [
            f"建线方式: {FIT_METHOD_LABELS[fitted.method]}",
            f"最大偏差绝对值: {deviation_mm:.6f} mm",
            f"相对弦长: {deviation_percent:.6f} %",
            f"最大弯度: {section.max_camber_mm:.6f} mm / {section.max_camber_percent:.6f} %",
            f"最大弯度位置: {section.max_camber_position_mm:.6f} mm / "
            f"{section.max_camber_position_percent:.6f} %",
            f"最大厚度: {section.max_thickness_mm:.6f} mm / {section.max_thickness_percent:.6f} %",
            f"最大厚度位置: {section.max_thickness_position_mm:.6f} mm / "
            f"{section.max_thickness_position_percent:.6f} %",
            f"前缘切线长度（{tangent_direction_label}）: "
            f"{resolved_tangent.length_mm:.6f} mm / "
            f"{resolved_tangent.length_percent:.6f} %",
            f"DXF: {dxf_path}",
            f"偏差报告: {result.report_path}",
        ]
        if leading.osculating_diameter_mm is not None:
            lines.insert(4, f"前缘切圆直径: {leading.osculating_diameter_mm:.6f} mm / "
                            f"{leading.osculating_diameter_percent:.6f} %")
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
