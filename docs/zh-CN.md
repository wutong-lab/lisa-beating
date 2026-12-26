# LISA 拍频论文复现指南

[论文正式版](https://doi.org/10.1051/0004-6361/202661374) · [English](../README.md) · [数据说明](../data/README.md)

## 在 Mac 或 Linux 上生成第一张图

用 Python 3.11 在工程目录创建环境。也可用 Conda 创建 Python 3.11 的独立环境，再从安装依赖的命令开始。

```bash
git clone https://github.com/wutong-lab/lisa-beating.git
cd lisa-beating
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip check
python reproduce.py verify
python reproduce.py figures --panel Fig1
```

打开 `results/figures/Fig1.pdf` 即可查看两幅像和拍频信号。轨道文件、波形和响应程序已放在仓库内。请保留原始笔记本里的输出，表 2 的筛选需要读取日志。

## 重算主文和绘制附图

```bash
python reproduce.py figures
python reproduce.py verify --source results/figures
python reproduce.py population
python -m unittest discover -s tests -v
```

每个面板生成 PDF 与 PNG。主文四个面板从轨道和源参数开始计算，同时保存 NPZ 数组。图 2 的两个网格各有 10,000 个点，各抽 300 个点与直接 FFT 对照。加上 `--exact` 可逐点用直接 FFT 重算。图 3 中时延超过第一像旋近窗口时，理论失配为零。

附图 A.1 默认读取 7,013 行原始后验，使用全部样本计算分位数，固定抽取其中 4,500 行估计联合概率密度。原图把未延迟项 `mu_plus` 标作 μ₋，把延迟项 `mu_minus` 标作 μ₊。如需按原始变量名显示，可执行

```bash
python reproduce.py figures --panel FigA1 --raw-labels
```

`population` 复核留存的 500 个系统。488 个成功信号中的前 196 个构成分析样本，92 个满足时间重叠条件，其中 14 个通过失配阈值。两个比例分别为 7.14% 和 15.22%。历史随机取向没有全部保留下来，这一步沿用保存的匹配结果，不能视为一次新的独立种群模拟。

## 检查似然或启动独立采样

```bash
python -m pip install -r requirements-inference.txt
python reproduce.py check --points 8
python reproduce.py sample-test --out results/pilot
```

将点数改为 `7013` 即可逐行核对原始后验的对数似然。`sample-test` 只检查采样程序能否启动并保存，输出不可用于物理推断。需要独立计算完整后验时，在新目录中运行以下命令。

```bash
python reproduce.py sample --seed 20260604 --out results/new-run
```

原计算约运行 37.8 小时，新的串行计算可能更久。Linux 的 fork 环境支持 `--pool`。如需续跑，只对自己生成的检查点使用原命令加 `--resume`。详见[采样说明](../README.md#optional-likelihood-and-sampling-environment)。
