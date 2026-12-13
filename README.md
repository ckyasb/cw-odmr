# cw-odmr

CW-ODMR 谱线拟合与宽场量子钻石显微镜（QDM）GPU 加速代码仓库。

- `cwodmr/`：96×96 CW-ODMR 原始 TIFF 复现（±50 MHz 窗口）与自定义 CUDA/Numba 拟合核（`cwodmr/gpu_kernels/`）
- `gpufit/`：整合活跃集迭代、寄存器 6×6 求解与单 warp 五合一融合求值内核的 Gpufit CUDA 源码
- `qdmpy-core-gpu/`：整合全 GPU 驻留管线（`src/qdmpy/gpu/`）的 `qdmpy-core`
- `benchmarks/`：多后端加速测试与逐位一致性/确定性验证脚本

---

## 最终加速比

测试硬件：**Intel Xeon Gold 5320 CPU（104 逻辑核） + NVIDIA A100 80 GB PCIe GPU**

### 1. 宽场 QDM 全流程（1200×1920，921.6 万条 $^{14}\mathrm{N}$ 三峰谱）

| 实现 | 估计量 | 全流程耗时（冷 / 热） | 相对本工作 v3 MLE 加速比 |
|---|---:|---:|---:|
| CPU SciPy（单核） | LSE | 25073.5 s (7.0 h) | 12136× |
| CPU SciPy（104 进程） | LSE | 539.3 s | 261× |
| CPU PyTorch（26 线程，最快 CPU） | LSE | 238.8 s | **116×** |
| 原版 GPU（`qdmpy-core` + 原版 Gpufit） | MLE / LSE | 83.5 s / 108.2 s | **40×** / 52× |
| **本工作 v3（全 GPU 管线 + 改写 Gpufit）** | **MLE** | **2.07 s / 1.83 s** | **1.0×（基准）** |
| 本工作 v3（LSE 模式） | LSE | 2.92 s / 2.71 s | 快于最快 CPU **82×**（拟合提速 **19×**） |

> 改写版 Gpufit 与原版在真实数据及 9 类合成模型上 **0 位差**；端到端与原版 CPU+Gpufit 99.9999% 峰位逐位一致（最大差 `0.004 MHz`）。

### 2. 96×96 CW-ODMR 实测数据与尺度扩展（±50 MHz 单峰拟合）

| 测试负载 | CPU SciPy（单核 / 32 核） | Numba 104 线程 | 自定义 CUDA FP64（核 / 总计） | Gpufit 原版 → 改写（设备接口） | GPU 加速比（vs 单核 / 32 核） |
|---|---:|---:|---:|---:|---:|
| Loop 13（96×96，9,216 谱） | 4.62 s / 297.3 ms | 6.20 ms | 2.28 / 3.94 ms | 4.86 → 0.74 ms (LSE) | **1171× / 75×**（核 2026×） |
| 全部 13 轮纯拟合（119,808 谱） | ~60.1 s\* / 4.22 s | 52.5 ms | 13.7 / 16.8 ms | 34.1 → 24.8 ms (MLE) | **3580× / 251×** |
| 全部 13 轮端到端（含 1300 TIFF） | ~60.7 s\* / 4.91 s | 0.74 s | **0.709 s** | — | **86× / 6.9×** |
| 真实谱平铺 1200×1920（230 万谱） | ~1155 s\* / ~74.3 s\* | 1.16 s | 177 / 348 ms | **225 → 85.7 ms (MLE, 2.63×)** | **3320× / 214×** |

*\* 带 `*` 项按 96×96 实测吞吐率线性外推；自定义 CUDA FP64 与 SciPy 峰位最大差 `1.84×10⁻⁶ MHz`，改写版 Gpufit 与原版 0 位差。*

---

## 如何使用

### 1. 编译 `gpufit`（CUDA ≥ 12，CMake ≥ 3.18）

```bash
cd gpufit
cmake -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=80
cmake --build build -j
# 输出：gpufit/build/Gpufit/libGpufit.so
```

### 2. 验证 Gpufit 逐位一致性与确定性

```bash
python benchmarks/qdmlab_baseline/test_gpufit_models_ab.py \
  --stock /path/to/stock/libGpufit.so \
  --active gpufit/build/Gpufit/libGpufit.so

python benchmarks/qdmlab_baseline/test_gpufit_determinism.py \
  --lib gpufit/build/Gpufit/libGpufit.so
```

### 3. 安装并运行宽场 QDM 全 GPU 管线（`qdmpy-core-gpu`）

需要 PyTorch CUDA、`nvidia-nvcomp` 与 `pyGpufit`（加载上述编译好的 `libGpufit.so`）：

```bash
cd qdmpy-core-gpu
pip install -e .

# 分阶段数值核验
python scripts/check_gpu_pipeline.py /path/to/Spherule_IRM1T /path/to/reference_gpu.npz out_check.json

# 端到端冷/热启动基准测试
python ../benchmarks/qdmlab_baseline/run_gpu_pipeline_bench.py /path/to/Spherule_IRM1T
```

### 4. 运行 96×96 CW-ODMR 复现与 GPU 加速基准

```bash
# 全流程复现（读取原始 TIFF，输出 13 轮拟合结果）
./cwodmr/run_repro.sh /path/to/raw_tiffs ./out_repro

# 多后端加速测试（SciPy / Numba / CUDA FP64 & FP32 / Gpufit）
CW_RAW_DIR=/path/to/raw_tiffs \
GPUFIT_STOCK_LIB=/path/to/stock/libGpufit.so \
GPUFIT_ACTIVE_LIB=./gpufit/build/Gpufit/libGpufit.so \
python benchmarks/bench_cwodmr_gpu.py
```
