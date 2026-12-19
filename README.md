# Turn7 · 无历史动作输入消融

本版用当前 90° RGB 图像和英文指令做一次导航决策。移除了历史 chunk 的 ID 嵌入、时间编码和归一化层。训练时处理器接收当前图像和指令，闭环中模型进程也仅接收这两项。模型没有历史长度、步号、历史画面或单独的动作序列预测头。

[训练数据与验证面板](https://huggingface.co/datasets/WaltzZ105/nav2-turn7-no-history) · [Matterport3D 使用协议](https://kaldir.vc.in.tum.de/matterport/MP_TOS.pdf)

## 消融边界

- 沿用同一套黄金轨迹单点标签、局部间距过滤、样本顺序和三头决策。26 个移动热点映射到以 F 结束的 1 至 4 步动作段。7 类分支负责 MOVE 及左右 60°、75°、90° 的原地转向。STOP 用末帧监督，概率达到 0.5 时优先停止。
- 执行器保留原防转圈规则。连续两次纯转后，若再次请求纯转，执行器会选择移动热图峰值。纯转判断和已执行动作日志都留在模拟器一侧。训练标签中的两个转向标志仅用于统计，不进入模型或损失。因而本实验检验的是**模型是否需要显式动作历史输入**。整个控制系统仍有上述防转圈状态。
- 共享参数沿用相同初始化。与含历史版本相比，训练参数减少 87,040 个，从 170,328,073 降至 170,241,033。策略标识和输出目录独立，不能加载有历史版本的优化器断点。

## 准备数据

在 HF 页面接受条款后以同一账号下载。需要约 15 GB 可用空间，模型和检查点另计。数据目录可放在代码仓库外面。HF 的原始目录包含 `metadata.tar` 和 `a800_data/rgb/*.bin`，解包程序检查文件名单和 SHA-256。

```bash
export NAV2_DATA=/absolute/path/to/turn7-data
hf auth login
hf download WaltzZ105/nav2-turn7-no-history --repo-type dataset --local-dir "$NAV2_DATA"
python3 unpack.py --data "$NAV2_DATA"
bash run.sh full-check
```

已有相同 Turn7 数据时，直接指定包含 `a800_data/`、`local_gold/`、`panel_val.json.gz` 的目录，跳过下载解包。完整预检逐个检查 102 个 RGB 分片，核验 725,466 行，抽取第 1、200 和 2,268 步的真实图像，测试装批、掩码梯度、解码器和防转圈。快速检查用 `bash run.sh check`。两种检查均不更新权重。

|数据或设置|取值|
|---|---|
|指令 / 轨迹 / 独立决策帧|30,752 / 12,134 / 284,938|
|移动 / 纯转向 / STOP|632,374 / 62,340 / 30,752|
|有效单点移动监督|608,710，屏蔽行仍参与类型和停车监督|
|图像 / 原子动作|640 × 480，90°，前进 0.25 m，转向 15°|
|训练|每卡 80 × 4 卡 × 累积 1，全局 320，单轮 2,268 步，末批 26 行有效|
|优化|AdamW，峰值 6e-5，预热 30 步，余弦衰减，LoRA 秩 8、alpha 16|
|评测|固定 128 条 R2R val_unseen 指令，每 200 步及第 2,268 步，300 个原子动作上限|

## 训练和评测

在 Linux 上使用四张空闲的 80 GB A800 或相当配置。训练环境使用 Python 3.12、PyTorch 2.6.0+cu124、Transformers 5.20.2、NumPy、Pillow 和适配 Qwen3.5 的运行时。准备本地 [Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B) 权重及处理器。独立的模拟器 Python 环境需能导入 Habitat Lab、Habitat Sim 0.2.4、R2RVLN-v1 配置、NumPy 和 Pillow，并支持 EGL。自行向 [Matterport3D](https://niessner.github.io/Matterport/) 申请验证场景。数据包不含场景网格或模型权重。

```bash
export NAV2_PYTHON=/absolute/path/to/train-env/bin/python
export NAV2_MODEL=/absolute/path/to/Qwen3.5-4B
export NAV2_SIM_PYTHON=/absolute/path/to/habitat-env/bin/python
export NAV2_EVAL_SCENES=/absolute/path/to/scene_datasets
# 若模拟器依赖独立搜索路径，再设置 NAV2_SIM_PYTHONPATH、NAV2_SIM_LD_LIBRARY_PATH
export CUDA_VISIBLE_DEVICES=0,1,2,3
bash run.sh train
```

训练和评测写入 `runs/no_history/`。中间检查点会在每卡至少空闲 24 GiB 时评测，结束后补齐缺失项。相同配置重新执行可从本实验自身的恢复点继续。查看 `metrics.jsonl`、`published/` 和 `eval-*/summary.json`。训练日志中的专家热点命中与闭环 SR 含义不同。对照时配对相同检查点、相同指令并共同报告 SR、SPL、进圈率、进圈后成功比例和每百次前进碰撞次数。

### 主要入口

[模型](model.py) · [数据](dataset.py) · [预检](check.py) · [训练](train.py) · [模拟器](runner.py) · [闭环评分](eval128.py) · [评测调度](eval_schedule.py)
