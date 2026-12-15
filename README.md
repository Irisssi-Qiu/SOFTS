# SOFTS 主实验复现

使用 [SOFTS](https://github.com/Secilia-Cxy/SOFTS) 的 STAR 随机池化模型进行多变量时间序列预测。历史窗口固定为 96 步，12 个数据集各有 4 个预测长度，每组使用 2021 至 2025 五个随机种子，共 240 次训练。

| 数据集 | 预测长度 |
|---|---|
| ETTh1、ETTh2、ETTm1、ETTm2、ECL、Weather、Traffic、Solar-Energy | 96、192、336、720 |
| PEMS03、PEMS04、PEMS07、PEMS08 | 12、24、48、96 |

## 运行

使用 Python 3.9 与支持 CUDA 12.8 的 GPU 环境。按 datasets.txt 中的来源、相对路径和 SHA-256 准备数据。

```bash
python3 -m pip install --extra-index-url https://download.pytorch.org/whl/cu128 -r requirements.txt
# 预览全部任务
python3 main.py
# 执行一个组合
python3 main.py --dataset ETTh1 --horizon 96 --seed 2021 --execute
# 运行全部组合，跳过已成功完成的任务
python3 main.py --execute
```

main.py 读取 configs.json 中的 48 套正式参数，通过 SOFTS_SEED 设置随机种子，再调用 run.py。每次训练使用独立工作目录，测试集 MSE 与 MAE 在 runs 下对应任务的 train.log 末尾。按数据集汇总时，先对每个种子的四种预测长度取均值，再计算五个种子的均值和样本标准差。

模型见 models/SOFTS.py，编码层见 layers，数据读取与窗口划分见 data_provider，训练与评估见 exp，学习率、早停和时间特征见 utils。

原始代码版本为 f5d35fd7c3e716b6383ce6d3cc42c131e32c3c44，保留原 MIT 许可。此仓库加入多种子控制及批量运行入口，仅包含主实验代码与配置。
