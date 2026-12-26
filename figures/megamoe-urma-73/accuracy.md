# MegaMoE URMA 逐例精度验证

[200 个独立 case 的结果](accuracy_cases.csv) · [38 个连续调用专项的末轮记录](accuracy_special.csv)

本轮核验 [PR #73](https://github.com/Ascend/DeepEP/pull/73) 的 `1146b47` 内核。`dc6ccbb` 仅将掩码测试的重复次数恢复为主线三轮，内核和选路与 `1146b47` 相同。性能图表来自更早的 `dee731d`，没有在这次精度验证中计时。

## 结果

200 / 200 通过。共检查 1,200 份互不重复的 rank 输入、945,576 个 token 和 5,224,243,200 个输出元素。全部输出有限，所有专家计数一致。混合误差超过 0.01 的元素为 0，最大绝对误差为 0.0009765625。最差 rank 相对 RMSE 为 0.00219328（DeepSeek V4.1 Flash，EP8，BS 1）。另记录最差 token 的相对 RMSE 为 0.01979233（同模型，EP4，BS 12288），该项仅用于诊断。

| 配置 | EP4 通过 | EP8 通过 | 全部 token | 最差 rank 相对 RMSE | 最大绝对误差 |
|---|---:|---:|---:|---:|---:|
| smoke | 20 / 20 | 20 / 20 | 7,572 | 0.00010766 | 0.00024414 |
| model_1 | 20 / 20 | 20 / 20 | 134,736 | 0.00160065 | 0.00097656 |
| DeepSeek V4.1 Flash | 20 / 20 | 20 / 20 | 533,796 | 0.00219328 | 0.00042725 |
| DeepSeek V4 Pro，S=0 | 20 / 20 | 20 / 20 | 134,736 | 0.00106284 | 0.00012207 |
| DeepSeek V4 Pro，S=1 | 20 / 20 | 20 / 20 | 134,736 | 0.00182021 | 0.00048828 |

## 覆盖范围

每行代表一次分布式调用，包含所有参与 rank。每种模型配置分别在 EP4、EP8 使用 20 个不同的每卡 BS，共 200 个 case。五份配置分别为 smoke、model_1、DeepSeek V4.1 Flash、DeepSeek V4 Pro（S=0）和 DeepSeek V4 Pro（S=1）。同一配置和 EP 内共用一组权重，每个 case 的输入、路由以及权重种子都可由 [矩阵](cases_matrix.py) 重建。每个 rank 的激活输入随机种子为 `seed + rank × 1009 + BS`，1,200 份 rank 输入摘要均单独核对。

- 102 组均衡路由，46 组随机选专家并允许负路由权重，52 组将所有 token 路由至固定的前 K 个专家。
- 182 组 FP8 和 18 组 BF16 输入。BF16 只覆盖 smoke，BS 大于 512 的场景均为均衡路由。
- 四份非 smoke 配置都覆盖 BS 2047、2048、2049。所有设备调用显式指定 URMA，自动选路边界另由 CPU 单测覆盖。
- 独立用例为定长、路由权重在 GMM2 之后相乘。掩码、变长、Eager 及 ACLGraph 专项单列，未计入这 200 个 case。

## 如何判定

[设备采集](cases_capture.py) 先将输出填为 NaN，清零接收计数，然后对每个输入执行一次前向。检查实际后端为 URMA 且 LL 关闭。所有 rank 采集完整后，[CPU 对比](cases_evaluate.py) 按输入摘要、模型配置、种子、路由和 rank 校验对应关系，对照仓库 `golden.generate` 生成或通过完整性校验的缓存，检查全部 token 的每个输出元素和每个专家的接收数。

每个 rank 都需满足以下条件。

1. 输出有限、形状一致、所有专家的计数完全一致。
2. 满足 `golden.compare` 默认门限。混合误差大于 0.01 的元素比例不超过 5%，最大混合误差不超过 0.1。
3. 全 rank 内的相对 RMSE 小于 0.02。CSV 中的 `rank_rmse` 为各 rank 的最大值。`worst_token_rmse` 是仓库 `row_relative_rmse` 给出的诊断量，未单独设限。`bad_elements` 为所有 rank 超过 0.01 的元素总数。

## 复现

在装好 PR 版本及其依赖的单机 950DT POD 上执行。将三个 Python 文件放到同一空目录，按环境配置 CANN、SHMEM 与运行时。参考值可以在 CPU 上独立生成。以下命令按次序运行，采集阶段需要相应的空闲设备和可用的本机通信端口。

```bash
set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export DEEPEP_MEGAMOE_BACKEND=urma DEEPEP_MEGAMOE_URMA_CLOS=0 DEEPEP_MEGAMOE_URMA_DIRECT=1
for id in $(python cases_matrix.py); do
    python cases_matrix.py --prepare "$id"
done
for model in smoke model_1 deepseek_v4_1 deepseek_v4_pro deepseek_v4_pro_shared1; do
    for ep in 4 8; do
        export ASCEND_RT_VISIBLE_DEVICES=$(seq -s, 0 "$((ep - 1))")
        export DEEPEP_SHMEM_ENDPOINT=tcp://127.0.0.1:39832
        torchrun --standalone --nproc-per-node="$ep" cases_capture.py --model "$model"
    done
done
for id in $(seq 1 200); do
    python cases_evaluate.py --case "$id"
done
python cases_evaluate.py
```

汇总入口会拒绝缺项、重复输入摘要、配置不匹配及失败用例。运行时的原始张量保存在本地，公开结果只包含汇总指标和输入摘要。
