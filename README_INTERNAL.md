# Internal Notes

这个文件放实现层面的假设、限制和后续建议，不给第一次使用工具的人当主说明。

## 当前实现假设

1. 数据集根目录默认是 `data/Data_Mar27`
2. 模型查找目前只支持 `GLB`
3. front/back 归并规则目前依赖目录名
4. `rgb/` 和 `thermal/` 的对应关系目前按排序后的帧序号匹配
5. finalize 时会把同一对象所有视图下保存过的 `*_mesh_temperature.npy` 一起合成
6. 新的主 UI 基于 `Flask + HTML/CSS/JS canvas`
7. 预览渲染默认优先尝试 `pyrender`
8. 保存时的 UV bake 默认优先尝试 `torch-cuda`，不可用时回退到 CPU

## 当前归并规则

- `backxxx -> xxx`
- `reversedxxx -> xxx`
- `icedreversedxxx -> icedxxx`

更一般地说，当前代码会把目录名中的第一处 `reversed` 删除，再尝试归到对应对象。

## 当前限制

1. 浏览器 UI 已支持鼠标拖拽和键盘快捷键，但贴纸调整仍然是 2D screen-space 操作，不是直接在 3D 表面上点选或刷涂
2. 数据集级 UI 现在是交互式浏览器，不是无人值守批处理器
3. 没有模型的对象现在只能浏览，不能投影和 finalize
4. 模型虽然可以没有 baseColor，但必须有 UV
5. `finalize` 目前仍然基于保存过的帧结果，不会自动替你挑选好帧
6. 最终 `Finalize Object` 的 UV 合并、填补和 GLB 写出目前仍然主要是 CPU
7. `torch-cuda` bake 目前依赖 PyTorch CUDA，在 Windows + NVIDIA 上最有意义；没有 CUDA 时会自动退回 CPU

## 当前公开入口

- `scan-dataset`
- `serve-web-ui`
- `batch-csv2image`
- `extract-basecolor`
- `finalize-glb`

公开内容已经收敛为上述 5 个入口。

## 我对后续版本的建议

1. 把当前 screen-space 贴纸操作升级成真正的 mesh picking / gizmo 交互
2. 增加对象过滤、分组和搜索的更强可视化控件
3. 把 RGB/thermal/depth 的帧关联从“按排序配对”升级成“按元数据时间戳配对”
4. 增加 dataset 级别的无 GUI 批处理模式，便于复用已有 pose
5. 如果后续模型不一定是 `GLB`，需要把 projection 和 finalize 的输入层拆开

## 主要实现入口

- `tools/thermal_uv_tools.py`
  CLI、CSV 处理、模型加载、ray bake、UV 合成、GLB 写出
- `tools/thermal_uv_web.py`
  Flask 服务、浏览器 UI、预览渲染、保存/finalize API
- `README.md`
  面向使用者的安装和操作说明
