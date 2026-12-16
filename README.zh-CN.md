# G4-ScaffoldScreen 复现说明

解压后在含有 reproduce.py 的目录打开终端，使用 Python 3.12 运行以下命令。

~~~bash
python -m pip install -r requirements.txt
python reproduce.py
~~~

默认从两份初始数据表重新训练三个模型。输出在 runs/retrain 下。再次运行可指定新目录，例如 python reproduce.py --output runs/second。

1. 数据清洗。data/raw 中的 g4_fret_clean_data_smiles_dedup.csv 为整理后的 G4LDB 来源记录，inactive_smiles.csv 为 PubChem 背景结构。按最大 ΔTm 严格大于 15 °C 筛选正样本，进行结构标准化、去重，去除与正样本重叠的背景结构，随机抽取等量背景样本。
2. 骨架划分。按类别分别将 Bemis–Murcko 骨架分组，重建后逐行对照 data/processed/dataset.csv。训练、验证、测试各 866、186、184 条，每个集合中两类数量相同。该划分允许跨类别共享骨架。
3. 模型训练与集成。使用训练集拟合 RF、XGBoost 和 GIN，用验证集准确率搜索权重与分类阈值，在测试集计算 ROC-AUC、AP、F1、MCC 等指标。最终模型由 rf.joblib、xgb.json、model.pt、config.json 和 ensemble.json 共同描述。测试集逐条结果见 test_predictions.csv，汇总见 metrics.json。

## 样本表字段

| 字段 | 含义 |
|---|---|
| raw_smiles / smiles | 原始输入结构 / 标准化结构，均用 SMILES 表示 |
| label | 1 为强稳定剂，0 为背景对照。背景样本缺少统一实验条件下的阴性确认 |
| source | g4_positive 或 pubchem_inactive，沿用原始命名 |
| scaffold | Bemis–Murcko 骨架的 SMILES，无常规环骨架者记为 NO_SCAFFOLD |
| split | train、valid 或 test |
| ligand_ids / clean_smiles_id / ligand_count | 来源提供的配体编号、整理后结构编号及关联配体数 |
| fret_delta_tm_all / delta_tm_max | 已有 FRET 测量值及其最大值，单位为 °C |

## 核对论文结果

运行 python reproduce.py --mode weights 可加载包内模型重新预测，重新搜索权重和阈值，结果在 runs/weights 下。运行 python reproduce.py --mode rebuild 可从原始输入重建数据并重训两个树模型，同时加载论文 GIN。论文模型采用第 24 轮的 GIN 权重。重新训练 GIN 时，即使种子相同，线程数、硬件或底层数值计算差异也可能改变最佳轮次及最终集成参数。实测对照见 verification/README.md。
