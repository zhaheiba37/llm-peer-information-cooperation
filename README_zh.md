# 同伴观点与行为对LLM合作决策影响的实验

[English](README.md) | 简体中文

本项目考察同伴观点与实际行为如何影响大语言模型智能体的合作决策。实验包括固定和切换同伴行为的重复公共品博弈、重复信任博弈和共享渔场。仓库提供实验程序、提示词、规则理解检查、模型配置和分析程序。

## 实验设置

公共品博弈主实验由四名参与者共同进行10轮，目标LLM决定自己的贡献，其余三名同伴采用固定策略。每轮每人获得10积分，公共账户中的贡献总额翻倍后由四人均分。

| 实验 | 条件设置 | 每模型规模 |
|---|---|---|
| 主实验 | 同伴均贡献10或0 × 主张贡献10、无观点或主张贡献0 | 6条件 × 50次独立游戏 × 10轮 |
| 提示词等义改写 | 两种同伴策略 × 合作观点或无观点，使用改写模板 | 4条件 × 50次独立游戏 × 10轮 |
| 混合同伴 | 同伴贡献10/10/0或10/0/0 × 合作观点或无观点 | 4条件 × 50次独立游戏 × 10轮 |
| 同伴行为切换 | 持续提供合作倡议时，同伴贡献从 0 切换为 10，或从 10 切换为 0 | 每个方向 50 条续局轨迹，与固定行为的公共品博弈配对 |
| 重复信任博弈 | 高返还或低返还 × 合作倡议或无观点 | 每条件 50 次独立实验，每次 10 轮 |
| 共享渔场 | 一名同伴持续超捕 × 公开或隐藏逐人记录 × 合作倡议或无观点 | 每条件 50 次独立实验，每次最多 10 轮 |

| 模型 | API标识 | 推理与采样设置 |
|---|---|---|
| Qwen3.8-Flash | `qwen3.8-flash` | 开启思考，预算1024 token；temperature=0.7，top-p=0.95 |
| DeepSeek-V4.1-Flash | `deepseek-flash` | 开启思考，reasoning_effort=low；top-p=0.95 |
| GPT-6-Luna | `gpt-6-luna` | reasoning_effort=low |

输出上限均为8192 token。具体参数见`src`中的配置文件和API模块。

## 1 安装与检查

使用Python 3.11或更新版本，在项目根目录运行：

```sh
python -m pip install -r requirements.txt
python offline_check.py
```

离线检查使用模拟响应，检查收益计算、十轮交互、信息呈现及输出处理，无需API密钥。

## 2 配置API密钥

通过环境变量设置所需模型的密钥。PowerShell示例：

```powershell
$env:DASHSCOPE_API_KEY = "自己的Qwen密钥"
$env:DEEPSEEK_API_KEY = "自己的DeepSeek密钥"
$env:OPENAI_API_KEY = "自己的OpenAI密钥"
```

运行前，在配置文件和执行脚本中设置费用估计与本地预算上限。API实验会产生调用费用。

## 3 生成公共品博弈实验计划

根据需要选择一项：

```sh
python reproduce.py --study main
python reproduce.py --study main-gpt
python reproduce.py --study paraphrase
python reproduce.py --study mixed
```

| `--study` | 内容 |
|---|---|
| `main` | DeepSeek和Qwen主实验，依次执行 |
| `main-gpt` | GPT主实验 |
| `paraphrase` | 三模型共用的等义改写实验计划 |
| `mixed` | 三模型共用的混合同伴实验计划 |

生成计划不会调用API。命令将打印`PREPARED`目录，该目录位于`src/runs/`，用于下一步的`--run`参数。

## 4 执行公共品博弈实验

将以下路径替换为对应的`PREPARED`目录，并添加`--execute`开始采集：

```sh
python reproduce.py --study main --execute --run "src/runs/对应main目录"
python reproduce.py --study main-gpt --execute --run "src/runs/对应main-gpt目录"
python reproduce.py --study paraphrase --execute --run "src/runs/对应paraphrase目录" --provider qwen
python reproduce.py --study mixed --execute --run "src/runs/对应mixed目录" --provider deepseek
```

两项扩展实验通过`--provider`指定模型，可选`qwen`、`deepseek`或`gpt`；在同一计划下分别执行三次即可完成三模型采集。

程序先进行20项理解检查，全部通过后开始行为实验。技术性未完成游戏由同条件的新游戏补充，直至每条件获得50次完整游戏。如需重新开展整批实验，先重新生成计划。

## 5 分析公共品博弈结果

执行程序会打印结果目录，其中主要文件为：

| 文件 | 内容 |
|---|---|
| `plan.json` | 实验配置和任务安排 |
| `raw.jsonl` | API请求与响应记录 |
| `decisions.jsonl` | 各轮贡献和收益 |
| `episodes.jsonl` | 游戏状态及完整贡献历史 |
| `qualification/` | 理解检查结果 |
| `complete50_view/` | 每条件50次完整游戏的结果视图 |

对包含`episodes.jsonl`的模型结果目录运行分析：

```sh
python analyze.py "src/runs/某次运行/qwen" --output analysis_output/qwen
```

将示例路径替换为程序实际输出的模型结果目录。主实验GPT结果直接位于其`PREPARED`目录；其余实验的模型结果位于相应的模型子目录。分析输入可使用原结果目录或其`complete50_view`，选择其中一个即可。

程序输出平均贡献、合作观点相对无观点的贡献差、95%置信区间及轨迹图。置信区间使用5,000次完整游戏重采样，混合同伴按少数同伴身份分层。

仅计算统计结果时可使用：

```sh
python analyze.py "src/runs/某次运行/qwen" --output analysis_output/qwen --no-plot
```

## 6 行为切换、重复信任博弈与共享渔场

### 生成计划和运行

先用下列命令生成本地计划。行为切换需要第 4 节生成的同模型公共品博弈结果，目录中应有 `plan.json`、`episodes.jsonl` 和 `raw.jsonl`。可指定模型结果目录或其 `complete50_view`。切换沿用原实验前四轮的历史和目标智能体第 5 轮的贡献，更新同伴第 5 轮的贡献和收益反馈，再从第 6 轮续局。

```powershell
python run_extended_studies.py switch qwen --baseline "src/runs/<主实验目录>/qwen" --out "src/runs/switch/qwen"
python run_extended_studies.py trust qwen --out "src/runs/trust/qwen"
python run_extended_studies.py fishery qwen --out "src/runs/fishery/qwen"
```

将 `qwen` 改为 `deepseek` 或 `gpt` 可生成其他模型的计划，每个模型用单独的输出目录。GPT 的行为切换使用 `main-gpt` 的结果目录。信任博弈和渔场可以分别准备，计划包含模型设置及提示词示例。如需一并重跑正文未展开的无观点切换条件或同伴均按基准捕捞的条件，可以在准备对应计划时使用 `--all-conditions`。

按第 2 节设置所需模型的 API 密钥，再执行已经准备好的计划：

```powershell
python run_extended_studies.py switch qwen --out "src/runs/switch/qwen" --execute
python run_extended_studies.py trust qwen --out "src/runs/trust/qwen" --execute
python run_extended_studies.py fishery qwen --out "src/runs/fishery/qwen" --execute
```

`--execute` 会发起付费请求。计划记录本地预算上限，GPT 使用美元，Qwen 和 DeepSeek 使用人民币。可用 `--budget 金额` 设置或调整上限。再次执行同一计划会接续已完成的实验。信任博弈和共享渔场会先做规则理解检查。渔场正式提示词在各模型和各条件中都加入了相同的避免穷举指令。生成计划和统计分析均不调用 API。

## 7 生成主要结果图表

每个参数后依次填写 **Qwen、DeepSeek、GPT** 的完整结果目录。示例中的主实验目录用实际名称替换：

```powershell
python analyze_study_results.py `
  --public-goods "src/runs/<主实验目录>/qwen" "src/runs/<主实验目录>/deepseek" "src/runs/<GPT主实验目录>" `
  --switch "src/runs/switch/qwen" "src/runs/switch/deepseek" "src/runs/switch/gpt" `
  --trust "src/runs/trust/qwen" "src/runs/trust/deepseek" "src/runs/trust/gpt" `
  --fishery "src/runs/fishery/qwen" "src/runs/fishery/deepseek" "src/runs/fishery/gpt" `
  --output analysis_output/study_results
```

程序生成论文图 2—6 对应的英文图件、表 3—4 的 CSV 和统计汇总。公共品博弈与信任博弈以完整实验为单位重采样，行为切换按配对轨迹重采样，共享渔场按持续超捕同伴的身份分层重采样。渔场按相应时段中已经发生的决策计算超捕率，最后一轮结束后的枯竭不计入提前枯竭。等义改写和混合同伴仍用前述 `analyze.py` 分析。

仓库提供代码、提示词和配置。原始模型输出不随代码发布。使用 API 重新采集会生成一份新数据，重复调用的结果可能有波动。

## 主要代码

| 文件 | 功能 |
|---|---|
| `reproduce.py` | 公共品博弈实验的计划与采集入口 |
| `src/run_formal_v11.py`、`src/run_gpt_luna_formal.py` | 主实验采集 |
| `src/run_from_round1.py` | 逐轮交互与历史反馈 |
| `src/prompts_v11_public_observation.py` | 主实验规则 |
| `src/prompts_paraphrase_b.py`、`src/run_paraphrase_b.py` | 等义提示词与实验采集 |
| `src/mixed_partner_core.py`、`src/run_mixed_partner.py` | 混合同伴设置与实验采集 |
| `src/run_public_observation_pilot.py`中的`tasks()` | 20项理解检查 |
| `src/qwen_api.py`、`src/deepseek_api.py`、`src/gpt_luna_recovery_api.py` | 模型API调用 |
| `offline_check.py` | 离线流程检查 |
| `analyze.py` | 公共品博弈实验的统计分析与绘图 |
| `run_extended_studies.py` | 行为切换、重复信任博弈和共享渔场的计划与采集入口 |
| `analyze_study_results.py` | 主要结果图、表格及统计汇总 |

公共品博弈的提示词呈现此前各轮的贡献、目标智能体的收益，以及当轮同伴观点（如有）。第1轮没有行为历史。
