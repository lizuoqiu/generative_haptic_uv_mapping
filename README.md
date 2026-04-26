# Generative Haptic UV Mapping

这个工具用来做一件事：

把一组热成像拍摄数据贴到带 UV 的 3D 模型上，最后导出一个 `GLB`，里面是：

- 一个白膜底材
- 一个温度纹理层
- 两层都使用同一套 UV

如果同一个物体同时拍了正面和反面，工具会把两边保存下来的温度结果合并到同一个最终 GLB 里。

## 环境配置

推荐环境：

- Python `3.10` 及以上
- 已验证环境：Python `3.12.4`
- 推荐在项目根目录使用虚拟环境

### 1. 创建并进入虚拟环境

macOS / Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Windows PowerShell:

```powershell
py -3 -m venv .venv
.venv\Scripts\Activate.ps1
```

### 2. 安装依赖

```bash
python3 -m pip install --upgrade pip
python3 -m pip install -r requirements.txt
```

当前项目会用到这些核心包：

- `numpy`
- `scipy`
- `opencv-python-headless`
- `Flask`
- `pygltflib`
- `pyglet`
- `pyrender`

这里用的是 `opencv-python-headless`，因为项目的交互界面是浏览器 UI，不需要安装带桌面窗口的 OpenCV。

当前网页预览会优先尝试 `pyrender` 的 OpenGL 路径来加速 `Mesh Preview`。如果本机 OpenGL 环境不可用，工具会自动回退到 CPU 预览。

### 2.1 Windows + NVIDIA 可选加速

如果你最终会部署到 Windows + NVIDIA 显卡机器，并且希望：

- 网页预览更快
- 保存时的 `ray bake` 也尽量走 GPU

那么建议额外安装带 CUDA 的 PyTorch。

这个项目不会把 `torch` 写进默认 `requirements.txt`，因为：

- Windows / Linux / macOS 的安装方式不同
- NVIDIA CUDA 版本需要和目标机器匹配
- PyTorch 官方本身也建议按操作系统和 CUDA 版本选择安装命令

推荐直接按 PyTorch 官方安装页选择：

- OS: `Windows`
- Package: `Pip`
- Compute Platform: 选择适合目标机器的 CUDA 版本

官方页面：

- https://docs.pytorch.org/get-started/locally/

PyTorch 官方文档说明了：

- Windows 下支持用 `pip` 安装 PyTorch
- 有 CUDA-capable system 时，应选择适合机器的 CUDA 版本
- 可以用 `torch.cuda.is_available()` 验证 CUDA 是否已经可用

安装完成后，建议验证：

```bash
python3 - <<'PY'
import torch
print(torch.__version__)
print(torch.cuda.is_available())
PY
```

如果最后一行输出 `True`，这个项目的 `torch-cuda` bake 后端才会生效。

### 3. 验证环境是否正常

在项目根目录执行：

```bash
python3 tools/thermal_uv_tools.py --help
```

如果能看到下面这些命令，说明环境已经就绪：

- `batch-csv2image`
- `extract-basecolor`
- `scan-dataset`
- `serve-web-ui`
- `finalize-glb`

## 你需要准备什么

开始之前，只需要理解 4 个概念：

1. 数据集
   `data/Data_Mar27/...` 下面每个物体目录都包含 `thermal/`、`rgb/`、`depth/`、`meta/`
2. 模型
   每个物体最终需要一个 `GLB` 模型，而且模型必须有 `UV`
3. 贴图会人工调整
   你会在网页界面里把热图像一张“贴纸”一样放到 3D 模型上
4. 最终输出
   工具会输出白膜 + 热图层的双层 `GLB`

## 模型应该放在哪里

现在 `data/` 里的数据还没有完整模型，所以对象会先被扫描出来，但没有模型的对象不能保存贴图。

后续给模型时，推荐放在下面任意一种位置：

- `data/Data_Mar27/<collection>/<object>/model.glb`
- `models/<collection>/<object>.glb`
- `models/<collection>/<object>/model.glb`

当前工具只会自动查找 `GLB`。

## 正反面如何自动归并

工具会把这些命名视为同一个物体的不同视图：

- `backxxx` 会归到 `xxx`
- `reversedxxx` 会归到 `xxx`
- `icedreversedxxx` 会归到 `icedxxx`

例如：

- `carringcase1` + `backcarringcase1`
- `bottleddrink1` + `reversedbottleddrink1`
- `icedbottleddrink1` + `icedreversedbottleddrink1`

当你在同一个对象下分别保存了 front/back 的贴图后，按 `f` finalize，最终 GLB 会把这些视图一起合成。

## 普通用户推荐流程

### 第 0 步：确认目录

从项目根目录运行命令。默认会使用这些路径：

- 数据集：`data/Data_Mar27`
- 运行结果：`runs/dataset_sessions`
- 模型目录：`models`

如果 `models/` 目录还没有，可以自己创建：

```bash
mkdir -p models
```

### 第 1 步：先扫描数据集

这一步不会打开网页界面，只是确认工具有没有正确识别对象。

```bash
python3 tools/thermal_uv_tools.py scan-dataset \
  --data-root data/Data_Mar27 \
  --session-root runs/dataset_sessions
```

扫描结果会写到：

- `runs/dataset_sessions/dataset_manifest.json`

你可以先看这里面识别出来多少对象、哪些对象已经有模型。

### 第 2 步：打开浏览器画布贴图界面

```bash
python3 tools/thermal_uv_tools.py serve-web-ui \
  --data-root data/Data_Mar27 \
  --session-root runs/dataset_sessions \
  --models-root models
```

如果你想强制指定预览后端，可以加：

```bash
--render-backend auto
```

可选值：

- `auto`
  先尝试 `pyrender` / OpenGL 预览，失败时自动回退到 CPU
- `pyrender`
  强制使用 `pyrender` 预览；如果本机 OpenGL 不可用会直接报错
- `cpu`
  始终使用当前的 CPU 预览路径

如果你还想控制保存时的 UV bake 后端，可以再加：

```bash
--bake-backend auto
```

可选值：

- `auto`
  如果检测到 PyTorch CUDA 可用，就优先用 GPU 做 ray bake；否则回退到 CPU
- `torch-cuda`
  强制使用 PyTorch CUDA bake；如果没有装好 CUDA 版 PyTorch，会直接报错
- `cpu`
  始终使用当前 CPU bake 路径

如果模型面数比较多，或你发现 GPU 显存压力较大，可以再调：

```bash
--bake-max-pairs 4000000
```

这个值表示每个 CUDA batch 里最多处理多少个 `ray-triangle pairs`。值越大，通常越快，但显存占用也越高。

如果你只想看某一类物体，可以加：

```bash
--collection carringcase_Mar26
```

如果你只想看名字里包含某个词的对象，可以加：

```bash
--object-filter case
```

启动后终端会打印本地地址，例如：

```text
http://127.0.0.1:8501
```

把这个地址在浏览器里打开就可以开始贴图。

如果 `8501` 端口被占用，可以换一个端口：

```bash
python3 tools/thermal_uv_tools.py serve-web-ui \
  --data-root data/Data_Mar27 \
  --session-root runs/dataset_sessions \
  --models-root models \
  --port 8511
```

### 第 3 步：在网页里操作

这个网页界面是现在推荐的主入口。

窗口里主要有这些区域：

- 左上：模型预览
- 中上：模型 + 热图贴纸叠加预览
- 左下：当前热图
- 中下：对应 RGB 图
- 左侧边栏：对象、视图、帧、状态和可点击控件

最常用操作：

- 点击对象下拉框切换对象
- 点击 front/back 单选按钮切换视图
- 点击 `← Frame` / `Frame →` 切换上一张/下一张热图
- 鼠标拖动 `Mesh Preview` 旋转相机
- 鼠标滚轮缩放模型，`Shift + 滚轮` 调整 FOV
- 鼠标拖动 `Thermal Sticker Overlay` 移动贴纸
- 在 `Thermal Sticker Overlay` 上右键拖动或 `Alt + 拖动` 旋转贴纸
- 在 `Thermal Sticker Overlay` 上滚轮缩放贴纸，`Shift + 滚轮` 调整透明度
- 也可以继续拖动 `Camera` 和 `Sticker` 里的滑块
- 点击 `Save Current Frame` 保存当前帧
- 点击 `Save + Next` 保存后直接进入下一张
- 点击 `Reset Pose` 重置当前帧参数
- 点击 `Finalize Object` 把当前对象所有已保存的 front/back 结果合成最终 GLB

浏览器里也保留了键盘操作：

- 相机：`i/m`、`j/l`、`u/o`、`[` `]`
- 贴纸：`w/a/s/d`、`q/e`、`z/x`、`c/v`
- 工作流：`Enter` 保存、`Shift + Enter` 保存并下一张、`t` 锁定贴纸、`n/p` 切对象、`b` 切视图、`,/.` 切帧、`r` 重置、`f` finalize

## 最终结果会放在哪里

每个对象都会有自己的 session 目录：

```text
runs/dataset_sessions/<collection>/<object>/
```

里面常见的内容有：

- `views/<view>/thermal_processed/`
- `views/<view>/poses/`
- `views/<view>/projected/`
- `uv/basecolor.png`
- `final/`

最终 GLB 默认会输出到：

```text
runs/dataset_sessions/<collection>/<object>/final/<object>_white_thermal.glb
```

同目录里还会有：

- `white_uv.png`
- `temperature_uv_overlay.png`
- `temperature_uv_filled.npy`
- `temperature_uv_filled_turbo.png`

说明：

- 网页里每次点击 `Save Current Frame` 时，会先把当前帧烘焙成该帧自己的 `*_mesh_temperature.npy`
- 点击 `Finalize Object` 时，会把这个对象 front/back 的所有已保存温度 UV 合并起来
- 最后会直接生成白膜底材 + 热图层的双层 `GLB`

也就是说，“贴完以后生成 UV mapping 和最终 GLB” 这一段已经串好了。

## 如果对象还没有模型

没有模型时，这个对象仍然会出现在 GUI 里，方便你提前浏览数据集。

但是此时：

- 不能保存贴图
- 不能 finalize 成 GLB
- 右侧状态栏会显示模型缺失

等你把 `model.glb` 放到约定位置后，重新打开工具即可开始贴图。

## 常见问题

### 1. 命令找不到 `cv2` 或 `flask`

通常是虚拟环境没有激活，或者依赖没有安装完整。重新执行：

```bash
source .venv/bin/activate
python3 -m pip install -r requirements.txt
```

Windows 则先执行：

```powershell
.venv\Scripts\Activate.ps1
```

### 2. 浏览器打不开页面

先确认终端里是否已经输出了类似：

```text
http://127.0.0.1:8501
```

如果有输出但打不开，常见原因是端口冲突。可以改用 `--port 8511` 之类的新端口重新启动。

### 3. 页面能打开，但对象不能保存

最常见原因是当前对象还没有 `model.glb`。先把模型放到 README 上面约定的位置，再重新打开网页。

### 4. 预览感觉卡

当前预览仍然是 Python 后端渲染后再传到浏览器，不是纯前端 WebGL，所以性能主要吃 CPU。

现在 `Mesh Preview` 会优先尝试 `pyrender` 的 OpenGL 预览后端；如果状态栏显示 `PYRENDER`，说明你已经在走这条较快的路径。

但要注意：

- 预览加速的是网页里的 `Mesh Preview`
- 默认情况下，点击保存时的 mesh 射线投射仍然可能走 CPU
- 如果你装了 CUDA 版 PyTorch，并使用 `--bake-backend auto` 或 `--bake-backend torch-cuda`，保存时的 ray bake 会优先尝试 GPU
- 最终 `Finalize Object` 的 UV 合成和 GLB 写出仍然主要是 CPU

如果你感觉最卡的是“点击保存”的那一下，优先检查两件事：

1. 当前状态栏里保存结果是否显示 `bake=TORCH-CUDA`
2. `torch.cuda.is_available()` 是否真的为 `True`

如果你的机器压力比较大，可以先降低预览分辨率：

```bash
python3 tools/thermal_uv_tools.py serve-web-ui \
  --data-root data/Data_Mar27 \
  --session-root runs/dataset_sessions \
  --models-root models \
  --render-width 720 \
  --render-height 480
```

## 还有哪些命令

如果你不是按整个数据集工作，也可以继续使用这些命令：

- `scan-dataset`
- `serve-web-ui`
- `batch-csv2image`
- `extract-basecolor`
- `finalize-glb`

查看完整帮助：

```bash
python3 tools/thermal_uv_tools.py --help
```

## 第一次使用时的建议

建议按这个顺序：

1. 先跑一次 `scan-dataset`
2. 确认对象分组是不是对的
3. 给你想处理的对象补上 `model.glb`
4. 再打开网页界面做逐帧贴图
5. front 和 back 都保存完之后按 `f` 生成最终 GLB

## 其他说明

- 主 README 只保留给使用者看的说明
- 命名规则、当前限制和后续建议在 [README_INTERNAL.md](/Volumes/Scott/generative_haptic_uvmapping/README_INTERNAL.md:1)
