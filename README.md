# Airfoil to DXF

<p align="center"><img src="icon/icon-512.png" width="160" alt="程序图标"></p>

将归一化翼型 `.dat` 文件转换为带量纲的 DXF 文件（用于 CAD 软件导入），并同时生成一张 JPG 预览图。

## 📥 直接下载（免编译）

面向只需要使用、不需要编译的机械/航空工程师，直接下载打包好的可执行文件即可：

[⬇️ 下载 AirfoilDATtoDXF.exe（最新版）](https://github.com/MagicJuGong/AirfoilDATtoDXF/releases/latest/download/AirfoilDATtoDXF.exe)

双击运行，无需安装 Python。历史版本见 [Releases 页面](https://github.com/MagicJuGong/AirfoilDATtoDXF/releases)。

## 功能

- 解析 SELIG 格式的翼型坐标文件（`.dat`）
- 按用户指定的弦长缩放坐标，生成带量纲的翼型曲线
- 在 DXF 中输出三个图层：
  - **AIRFOIL_CURVE** — 翼型多段线
  - **CHORD_LINE** — 中弦线 `(0, 0) → (弦长, 0)`
  - **AIRFOIL_POINTS** — 各坐标点
- 输出文件名自动带量纲后缀，如 `S8036_200mm.dxf`
- 同时生成同名 JPG 预览图（固定 1000×600 归一化画布：前缘 X=0、后缘 X=1000、中弦线 Y=300，黑色轮廓 + 蓝色中弦线 + 红色坐标点），如 `S8036_200mm.jpg`

## 依赖

- Python 3.10+（代码使用了 `Path | str` 联合类型语法）
- 生成 JPG 预览图需要 [Pillow](https://python-pillow.org/)：

```bash
pip install pillow
```

> 不装 Pillow 时仍可生成 DXF；若开启 JPG 生成（默认开启）会提示先安装 Pillow。

## 用法

```bash
# 默认弦长 100mm → 输出 S8036_100mm.dxf
python airfoil_to_dxf.py Airfoils/S8036.dat

# 指定弦长 200mm → 输出 S8036_200mm.dxf
python airfoil_to_dxf.py Airfoils/S8036.dat -c 200

# 指定输出路径
python airfoil_to_dxf.py Airfoils/S8036.dat -c 200 -o output/my_airfoil.dxf

# 只生成 DXF，不生成 JPG
python airfoil_to_dxf.py Airfoils/S8036.dat -c 200 --no-jpg
```

## 参数

| 参数 | 说明 |
|---|---|
| `input` | 翼型 `.dat` 文件路径（必需） |
| `-c`, `--chord` | 弦长，单位 mm（默认 `100`） |
| `-o`, `--output` | 输出 DXF 路径（可选，默认与输入同目录、自动命名） |
| `--no-jpg` | 不生成 JPG 预览图（默认会一并生成） |

## 图形界面 (GUI)

项目附带一个图形界面，便于在内网/无 Python 环境的电脑上操作：

```bash
python gui.py
```

界面提供：选择 `.dat`/`.txt` 文件、设置弦长、可选输出目录、是否生成 JPG，以及「确认输出」按钮；转换成功后弹出提示、显示生成的文件路径，并在窗口内直接预览生成的 JPG 图片。

## 打包为 exe（离线使用）

用 PyInstaller 打包成单文件、无控制台窗口的 exe，拷贝到内网电脑双击即可运行：

```bash
pip install pyinstaller
pyinstaller --noconfirm --clean --onefile --windowed --name AirfoilDATtoDXF --icon icon/app.ico --add-data "icon/app.ico;icon" gui.py
```

生成的 `dist/AirfoilDATtoDXF.exe` 已内嵌 Python 运行时、Pillow 和程序图标，目标电脑无需安装 Python。

图标文件位于 `icon/` 目录：`icon-1024.png`、`icon-512.png` 为源图标，`icon/app.ico` 是由 1024 PNG 生成的多尺寸图标（16/24/32/48/64/128/256），同时用于 exe 图标和窗口图标。

## 支持的 .dat 格式

- SELIG 格式：首行为翼型名称（字母开头），后续行为 `x y` 坐标
- 坐标需归一化（`x` 在 0~1 范围）
- 支持 `#` 开头的注释行

示例：

```
S8036 (16%)
       1.00000     0.00000
       0.99759     0.00046
       0.99095     0.00217
       ...
```

## 导入 CAD

生成的 DXF 文件可直接导入 AutoCAD、Rhino、Fusion 360 等 CAD 软件。导入后可在图层管理器中看到三个图层，便于分别控制显示。
