# 从原始日志复现三组排序实验

从仓库根目录依次执行以下命令。示例适用于 Linux Bash 和 Windows Git Bash。每个训练脚本会在指定位置新建运行目录，重新运行时需使用新的输出路径。原实验使用 CPU、Python 3.13 和 PyTorch 2.12.1，完整验证集含约 452 万行候选，建议分步运行。不同软件版本或设备可能造成末位差异。

## 环境和数据

```bash
python -m venv .venv
# Linux
source .venv/bin/activate
# Windows Git Bash 则使用 source .venv/Scripts/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python scripts/download_kuairand.py
python scripts/prepare_dataset.py --data-dir data/raw/KuaiRand-Pure/data --output-dir data/processed_v1 --max-history 50 --validation-end 20220429
python scripts/validate_processed.py --raw-data-dir data/raw/KuaiRand-Pure/data --processed-dir data/processed_v1
```

下载脚本获取 KuaiRand-Pure 并校验 MD5（`0820331067a3784d9691136f772b35a7`）。以下实验使用普通曝光日志。对每个用户，将截止日之后目标窗内的长播视频去重，再扣除其最近保留的最多 50 个不同长播视频，得到评估目标。每位至少有一个目标的用户对应一个查询。[官方数据发布页](https://zenodo.org/records/10439422)

| 候选目录简称 | 召回拟合截止日 | 目标区间（2022 年） | 用途 |
|---|---|---|---|
| A | 04-13 | 04-14 至 04-17 | 较早漏斗实验训练 |
| B | 04-17 | 04-18 至 04-21 | 较早滚动验证、主开发实验训练 |
| C | 04-21 | 04-22 至 04-29 | 树融合、精排对照、固定权重漏斗验证 |
| D | 04-29 | 04-30 至 05-08 | 已冻结的 DIN 时间评估 |

```bash
# 以下变量、函数在同一个 Bash 会话中复用，所有中间结果写入 outputs/reproduce/
set -e
R=outputs/reproduce
A=$R/pool_a; B=$R/pool_b; C=$R/pool_c; D=$R/pool_d
pool() {
  python scripts/build_multichannel_candidates.py --output-dir "$1" --fit-end-date "$2" --evaluation-start-date "$3" --evaluation-end-date "$4" --top-k 100 --neighbors-per-item 150 --max-history 50
}
pool "$A" 20220413 20220414 20220417
pool "$B" 20220417 20220418 20220421
pool "$C" 20220421 20220422 20220429
```

## 1. 候选召回与梯度提升树融合

```bash
python scripts/evaluate_candidate_baselines.py --candidate-dir "$C"
python scripts/train_candidate_ranker.py --train-candidate-dir "$B" --validation-candidate-dir "$C" --feature-set base --negatives-per-query 50 --max-iter 120 --seed 42 --output-dir "$R/tree"
```

候选报告 `$C/report.json` 的 `average_union_candidates` 约为 274.08，`union.target_recall` 为 40.42%。固定 RRF（常数 60）和树模型使用相同的 16,506 个验证查询与候选。在 `$C/ranking_baselines.json` 的 `methods.rrf_k60` 和 `$R/tree/report.json` 的 `validation_metrics` 下比较 `hr@10`，对应 15.82% 和 17.08%。

## 2. 同参数规模精排选型与冻结评估

```bash
ranker() {
  python scripts/train_neural_candidate_ranker.py --model "$1" --seed "$2" --train-candidate-dir "$3" --validation-candidate-dir "$4" --train-fit-end-date "$5" --validation-fit-end-date "$6" --output-dir "$7" --feature-set fine --absolute-duration exclude --epochs 2 --negatives-per-query 50 --batch-size 4096 --learning-rate 0.001
}
for seed in 42 2026; do
  for model in din_parameter_matched multi_route_rankmixer; do
    ranker "$model" "$seed" "$B" "$C" 20220417 20220421 "$R/dev_${model}_${seed}"
  done
done
```

在四份 `$R/dev_*/report.json` 中查 `parameter_count` 和 `validation_metrics.ndcg@10`。同一模型的两个随机种子取算术平均。加宽 DIN 为 734,372 个参数、NDCG@10 为 5.46%，四路 RankMixer 为 734,303 个参数、5.29%。

冻结协议选用加宽 DIN，在 C 上训练，在 D 上评估。该日期段也用于更早的点式模型实验。[冻结配置](../configs/final_evaluation_v2.json)

```bash
pool "$D" 20220429 20220430 20220508
python scripts/evaluate_candidate_baselines.py --candidate-dir "$D"
for seed in 42 2026; do
  ranker din_parameter_matched "$seed" "$C" "$D" 20220421 20220429 "$R/final_din_$seed"
done
```

以 `$D/ranking_baselines.json` 中同池 ItemCF 为对照。DIN 双种子平均 HR@10 为 22.09%，ItemCF 为 17.83%，相差 4.26 个百分点。

## 3. 点击与长播的联合排序

这一组采用按查询分批的单头 DIN 作对照。两个变体共用采样器、特征和训练预算。对采样的用户–视频对，点击标签取训练目标窗内该对的最大点击值，缺少曝光记录时填零，长播正例按已点击处理。因此两头的输出用于候选排序。训练参数 `--auxiliary-weight 0.2` 控制点击监督，推理参数 `alpha` 控制点击分数在最终排名中的权重。

```bash
joint() {
  # 参数依次为 seed、训练池、验证池、两个历史截止日、训练标签起止日、输出目录；末尾可加漏斗开关
  python scripts/train_route_hard_ranker.py --seed "$1" --train-candidate-dir "$2" --validation-candidate-dir "$3" --train-fit-end-date "$4" --validation-fit-end-date "$5" --target-start-date "$6" --target-end-date "$7" --output-dir "$8" --hard-negative-ratio 0 --pairwise-weight 0 --epochs 2 --negatives-per-query 50 --batch-size 4096 --learning-rate 0.001 "${@:9}"
}
joint 42 "$A" "$B" 20220413 20220417 20220414 20220417 "$R/early_bce"
joint 42 "$A" "$B" 20220413 20220417 20220414 20220417 "$R/early_funnel" --funnel-click-long --auxiliary-weight 0.2
python scripts/calibrate_funnel_alpha.py --seed 42 --train-candidate-dir "$A" --evaluation-candidate-dir "$B" --fit-end-date 20220417 --checkpoint "$R/early_funnel/model.pt" --minimum-hr50 0.40679741149371 --alpha-grid 0 0.25 0.5 0.75 1 --output "$R/early_calibration.json"
```

较早窗（B）的历史 HR@50 门槛约为 40.68%，取过门槛方案中 NDCG@10 最高者。查看 `early_calibration.json` 的 `results` 与 `selected`。原实验选定 0.5，直接乘积对应 1。随后将点击权重固定为 0.5，在开发窗 C 复核。

```bash
for seed in 42 2026; do
  joint "$seed" "$B" "$C" 20220417 20220421 20220418 20220421 "$R/bce_$seed"
  joint "$seed" "$B" "$C" 20220417 20220421 20220418 20220421 "$R/funnel_$seed" --funnel-click-long --auxiliary-weight 0.2
  python scripts/calibrate_funnel_alpha.py --seed "$seed" --train-candidate-dir "$B" --evaluation-candidate-dir "$C" --fit-end-date 20220421 --checkpoint "$R/funnel_$seed/model.pt" --fixed-alpha 0.5 --output "$R/calibrated_$seed.json"
  python scripts/compare_candidate_rankers.py --first "$R/calibrated_$seed.parquet" --second "$R/bce_$seed/validation_predictions.parquet" --queries "$C/queries.parquet" --repetitions 500 --output "$R/bootstrap_$seed.json"
done
```

读取每个 `bootstrap_*.json` 的 `first_mean`（校准漏斗）和 `second_mean`（同训练协议的单头 DIN），各自对两个种子取平均。HR@10 从 18.76% 提升到 19.18%，NDCG@10 增加 0.14 个百分点。每个种子均以查询为单位配对重采样，区间见 `paired_query_bootstrap`。这组实验完成于 DIN 冻结评估之后，结果仅对应此前用于开发的 C 窗。
