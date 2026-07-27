# Airfoil to DXF

将归一化翼型 `.dat` 文件转换为带量纲的 DXF 文件，用于 CAD 软件导入。

## 功能

- 解析 SELIG 格式的翼型坐标文件（`.dat`）
- 按用户指定的弦长缩放坐标，生成带量纲的翼型曲线
- 在 DXF 中输出三个图层：
  - **AIRFOIL_CURVE** — 翼型多段线
  - **CHORD_LINE** — 中弦线 `(0, 0) → (弦长, 0)`
  - **AIRFOIL_POINTS** — 各坐标点
- 输出文件名自动带量纲后缀，如 `S8036_200mm.dxf`

## 依赖

仅需 Python 3.9+，无第三方依赖。

## 用法

```bash
# 默认弦长 100mm → 输出 S8036_100mm.dxf
python airfoil_to_dxf.py Airfoils/S8036.dat

# 指定弦长 200mm → 输出 S8036_200mm.dxf
python airfoil_to_dxf.py Airfoils/S8036.dat -c 200

# 指定输出路径
python airfoil_to_dxf.py Airfoils/S8036.dat -c 200 -o output/my_airfoil.dxf
```

## 参数

| 参数 | 说明 |
|---|---|
| `input` | 翼型 `.dat` 文件路径（必需） |
| `-c`, `--chord` | 弦长，单位 mm（默认 `100`） |
| `-o`, `--output` | 输出 DXF 路径（可选，默认与输入同目录、自动命名） |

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
