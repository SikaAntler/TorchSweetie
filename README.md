# TorchSweetie

TorchSweetie 是一个面向图像分类、图像检索和目标检测的轻量级 PyTorch 框架。

做实验时，经常要为不同实验重复编写相同的训练代码，而 Lightning、MMDetection 和 Detectron2 等框架比较重，直接修改源码来验证新想法也不方便。
于是便有了这个轻量的框架，方便复用代码和修改训练策略，我给它取名 TorchSweetie，希望用 PyTorch 做实验也能“甜”一点。

## 安装

项目要求 Python 3.14 或更高版本。
由于我的实验都在远程 Linux 服务器上完成，macOS 和 Windows 的兼容性尚未验证。
下面以 Miniconda 或 Miniforge 提供的 `conda` 为例，也可以使用其他虚拟环境管理工具。

```bash
conda create -n TorchSweetie python=3.14
conda activate TorchSweetie
git clone https://github.com/SikaAntler/TorchSweetie.git
cd TorchSweetie
```

推荐以可编辑模式安装，方便直接修改源码。按需要选择一条命令执行。

```bash
# 安装基础训练依赖
python -m pip install -e .

# 安装全部可选依赖，包括 ONNX 导出和 ModelOpt 混合精度转换工具
python -m pip install -e ".[all]"
```

## 训练与恢复

以下命令均在仓库根目录运行。仓库未附示例训练配置或数据集，请准备好自己的配置和数据，并将示例中的 `configs/model.yaml` 和实验目录替换为实际路径。

### 科研实验：从头复现

以图像分类为例，目标检测将 `--task classification` 改为 `--task detection` 即可。

```bash
python tools/train.py --task classification --cfg configs/model.yaml
```

每次启动都会在 `runs/<配置文件名（不含扩展名）>/` 下创建一个以时间戳命名的实验目录。
实验组和每个实验目录都会保存解析后的配置。
重复实验时，使用相同的配置和随机种子，并保持软件环境、硬件和数据一致。
如果训练中断，重新运行原命令即可从头开始。
改变实验条件做对比或消融时，请给新配置换一个文件名，以便区分实验组。

`train.seed` 默认为 `1997`。自定义组件可以在配置中引用 `${train.seed}` 初始化自己的随机数生成器。
科研实验可显式设置 `train.deterministic: true`。遇到 PyTorch 缺少确定性实现的算子时，训练会报错并指出对应的算子。
默认的 `train.checkpoint_interval` 为 `0`，此时不写续训检查点，评估和导出所用的权重仍按配置保存。

### 工程训练：从检查点继续

长时间训练前，将 `train.checkpoint_interval` 设为正整数。
分类按已完成的训练轮数（epoch）计算间隔；检测按已处理的训练批次（batch）计算间隔，到达间隔后，在当前梯度累积结束时保存；启用续训后，训练结束时也会保存一次。
主进程以原子替换方式更新实验目录中的 `resume.pt`，写入中断时仍可使用上一次成功保存的检查点。
恢复时根据 `resume.pt` 重建 `record.csv` 并还原当时的最佳权重。超出该检查点进度的 `best-*.pth`、`last-*.pth` 和 `epoch-*.pth` 会被清理，重跑相应轮次或批次后按配置重新保存。
分布式训练会向其他进程传播检查点读写期间的文件错误和可捕获的中断。若某个进程被系统直接终止（例如收到 `SIGKILL`），其余进程由启动器或进程组超时处理。

续训时保持保存间隔为正整数，在原训练命令中通过 `--resume` 指定**具体实验目录**。

```bash
python tools/train.py --task classification --cfg configs/model.yaml --resume runs/model/20261120-083000
```

`resume.pt` 的格式版本为 `1`。检查点保存模型和损失模块的状态、优化器、已配置的调度器、混合精度训练的梯度缩放器（AMP scaler）、指数移动平均（EMA）、训练进度和指标。

分类从下一轮开始。间隔设为 1 时，中断最多需要重算一轮，可按实际单轮耗时估算。检测根据已完成的迭代数和每个进程的数据加载器长度，定位到本轮的下一个批次。

恢复时会核对训练数据加载器的每进程批次数、训练与验证数据集提供的有序类别名，以及 Accelerate 实际使用的梯度累积步数。换机后请留意启动环境中的 `ACCELERATE_GRADIENT_ACCUMULATION_STEPS`。

分类准确率和检测 mAP 都按验证采样器实际提供的样本计算，包括有意重复抽取的样本。多卡验证时，各进程分担这些样本。

内置采样器用实验种子和数据遍历轮次确定采样顺序。
检查点保存采样进度。即使开启确定性算子，恢复后的 Dropout、数据增强和自定义生成器也可能产生不同的随机结果。
为分布式数据并行（DDP）编写自定义采样器时，各进程应使用相同的种子生成同一份全局样本序列，再由 Accelerate 分片。检测开启续训时，自定义采样器或批采样器需实现 `set_epoch(epoch)`，用实验种子和指定轮次独立重建该轮的索引顺序。顺序固定的自定义采样器可以将此方法实现为空操作。

换机时，复制整个实验目录，包括配置、检查点、日志和权重。显卡型号可以变化，数据集、类别顺序、进程数、每卡批大小、梯度累积和混合精度设置应保持一致。如果数据挂载路径或数据加载进程（worker）设置有变化，用 `--cfg` 指定在原配置基础上调整的本机副本。

## 评估、检索与导出

使用 `tools/test.py` 评估已保存的模型，例如，以下命令评估分类实验最后保存的权重。

```bash
python tools/test.py --task classification --exp runs/model/20261120-083000 --last
```

`tools/retrieval.py` 用于图像检索，`tools/export.py` 用于模型导出；它们和 `tools/test.py` 默认读取实验保存的配置，换机后也可以通过 `--cfg` 指定本机配置。

```

检测 ONNX 将 `resize` 和 `sliding` 写为与 `date`、`names` 同级的元数据键，值都是 JSON 数组字符串。
下面的命令将 `resize` 写为 `[2560,1280]`，将 `sliding` 写为 `[1280,0]`。
推理端先将整图缩放到指定宽高，再从左上角开始按横、纵步长取窗。
窗口宽高取自模型输入，本例取到两张左右相邻的 1280×1280 图像。

```bash
python tools/export.py --task detection --exp runs/model/20261120-083000 --last --device 0 \
    --input-size 1 3 1280 1280 --resize 2560 1280 --sliding 1280 0
```

`--resize` 和 `--sliding` 均默认为 `0 0`。`resize=[0,0]` 表示保留原图尺寸，`sliding` 的某一轴为零表示该轴只取起点 0，两项都省略时，原图宽高须与模型输入一致。
窗口必须恰好覆盖整图，逐轴检查时，图长等于窗长只取一窗，图长小于窗长时报错。
图长大于窗长时，步长须在 1 到窗长之间，且能整除图长与窗长之差。
指定缩放尺寸时由导出器校验，使用原图尺寸时由推理端对每张图校验。

评估和导出使用 `best-*.pth`、`last-*.pth` 或 `epoch-*.pth`。

要用这些权重初始化新实验，在配置中设置 `model._weights_`，新实验使用 `resume.pt` 续训。

## 开发指南

### 项目结构

命令行脚本位于 `tools/`，核心代码位于 `torchsweetie/`。

| 核心目录 | 职责 |
| --- | --- |
| `data/` | 数据集、数据变换、采样器和评估指标 |
| `models/` | 分类模型和检测器组件 |
| `engine/` | 训练、评估和导出流程 |
| `losses/`、`optim/` | 损失函数、优化器和调度器 |
| `retrieval/`、`utils/` | 检索相似度计算和通用工具 |

### 编码约定

- 遵循 `pyproject.toml` 中的 Black 和 Ruff 配置，沿用现有类型注解和现代 Python 语法。
- 函数和库模块使用 `snake_case`，类名使用 `PascalCase`，注册表常量使用全大写名称。
- 多词命令行脚本用连字符分隔，例如 `tools/k-fold-cross-validate.py`。
- 需要通过配置创建的组件，请注册到 `torchsweetie/utils/registry.py` 中对应的注册表。
- 自定义优化器工厂通常接收模型。损失模块含有独立的可训练参数时，工厂接收 `nn.ModuleList([model, loss_fn])`，可以通过 `module.parameters()` 遍历两者的参数。

### 运行单元测试

自动化测试位于 `tests/`，使用 Python 标准库 `unittest`。在仓库根目录运行完整测试集。

```bash
python -m unittest discover -s tests -v
```

项目目前没有设置测试覆盖率门槛。
