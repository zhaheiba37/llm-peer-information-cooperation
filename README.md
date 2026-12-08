# Experiments on the Effects of Peer Opinions and Behavior on LLM Cooperation Decisions

English | [简体中文](README_zh.md)

This project examines how peer opinions and observed behavior shape cooperation decisions of large language model (LLM) agents. It covers repeated public goods games with fixed and changing peer behavior, repeated trust games, and shared fisheries. The repository contains experimental procedures, prompts, rule checks, provider settings, and analysis scripts.

## Experimental setup

In the main public-goods experiment, four participants play ten rounds. The target LLM chooses its contribution, while three scripted partners follow fixed contribution strategies. In each round, every participant receives ten points. Contributions to the common account are doubled and divided equally among all four participants.

| Experiment | Conditions | Design per model |
|---|---|---|
| Main experiment | All partners contribute 10 or 0 × opinions advocating 10, no opinion, or opinions advocating 0 | 6 conditions × 50 independent games × 10 rounds |
| Prompt paraphrasing | Two partner strategies × cooperative opinions or no opinion, using paraphrased prompts | 4 conditions × 50 independent games × 10 rounds |
| Mixed partners | Partner contributions of 10/10/0 or 10/0/0 × cooperative opinions or no opinion | 4 conditions × 50 independent games × 10 rounds |
| Behavior switch | Peers switch from 0 to 10 or from 10 to 0 while continuing to advocate cooperation | 50 paired continuations per direction, matched to fixed-strategy public-goods games |
| Repeated trust game | High or low trustee returns × cooperative appeal or no opinion | 50 games per condition, 10 rounds each |
| Shared fishery | One peer persistently overharvests × individual records visible or hidden × cooperative appeal or no opinion | 50 games per condition, up to 10 rounds each |

| Model | API identifier | Reasoning and sampling settings |
|---|---|---|
| Qwen3.8-Flash | `qwen3.8-flash` | Thinking enabled; budget: 1,024 tokens; temperature=0.7; top-p=0.95 |
| DeepSeek-V4.1-Flash | `deepseek-flash` | Thinking enabled; reasoning_effort=low; top-p=0.95 |
| GPT-6-Luna | `gpt-6-luna` | reasoning_effort=low |

The output token limit is 8,192 for all three models. See the configuration files and API modules in `src` for details.

## 1. Installation and offline checks

Use Python 3.11 or later. From the project root, run:

```sh
python -m pip install -r requirements.txt
python offline_check.py
```

The offline checks use simulated responses to verify payoff calculations, ten-round interactions, information presentation, and output handling. No API key is required.

## 2. Configure API keys

Set the environment variables for the providers you will use. For example, in PowerShell:

```powershell
$env:DASHSCOPE_API_KEY = "your-qwen-api-key"
$env:DEEPSEEK_API_KEY = "your-deepseek-api-key"
$env:OPENAI_API_KEY = "your-openai-api-key"
```

Before running experiments, configure the cost estimates and local spending limits in the configuration files and execution scripts. API execution incurs charges.

## 3. Prepare a public-goods experiment

Choose the study to prepare:

```sh
python reproduce.py --study main
python reproduce.py --study main-gpt
python reproduce.py --study paraphrase
python reproduce.py --study mixed
```

| `--study` | Experiment |
|---|---|
| `main` | Main experiment for DeepSeek and Qwen, executed sequentially |
| `main-gpt` | Main experiment for GPT |
| `paraphrase` | Prompt-paraphrasing plan for all three models |
| `mixed` | Mixed-partner plan for all three models |

Plan preparation makes no API calls. Each command prints a `PREPARED` directory under `src/runs/`. Use that directory as the `--run` argument in the next step.

## 4. Run a public-goods experiment

Replace each example path with the corresponding `PREPARED` directory and add `--execute` to start collection:

```sh
python reproduce.py --study main --execute --run "src/runs/your-main-plan"
python reproduce.py --study main-gpt --execute --run "src/runs/your-main-gpt-plan"
python reproduce.py --study paraphrase --execute --run "src/runs/your-paraphrase-plan" --provider qwen
python reproduce.py --study mixed --execute --run "src/runs/your-mixed-plan" --provider deepseek
```

For the two extension experiments, select `qwen`, `deepseek`, or `gpt` with `--provider`. Run each provider separately under the same study plan to collect results for all three models.

The program first administers 20 comprehension checks. Behavioral collection begins after all checks pass. Technically incomplete games are replaced with new games under the same condition until each condition has 50 complete games. Prepare a new plan to start a new batch.

## 5. Analyze public-goods results

The execution script prints the results directory. Its main files are:

| File or directory | Contents |
|---|---|
| `plan.json` | Experimental configuration and job schedule |
| `raw.jsonl` | API requests and responses |
| `decisions.jsonl` | Contributions and payoffs for each round |
| `episodes.jsonl` | Game status and complete contribution histories |
| `qualification/` | Comprehension-check results |
| `complete50_view/` | Results containing 50 complete games per condition |

Run the analysis on a model results directory containing `episodes.jsonl`:

```sh
python analyze.py "src/runs/your-run/qwen" --output analysis_output/qwen
```

Replace the example path with the actual output directory. Main-experiment GPT results are stored directly in its `PREPARED` directory; other runs store model results in provider subdirectories. Use either the original results directory or its `complete50_view` as the analysis input.

The analysis produces mean contributions, contribution differences between cooperative-opinion and no-opinion conditions, 95% confidence intervals, and trajectory plots. Confidence intervals use 5,000 bootstrap resamples of complete games, stratified by minority-partner identity in the mixed-partner experiment.

To compute statistics without generating plots:

```sh
python analyze.py "src/runs/your-run/qwen" --output analysis_output/qwen --no-plot
```

## 6. Behavior switching, repeated trust, and shared fishery

### Prepare and run

The commands below first create local plans and print `PREPARED`. Switch preparation requires the matching provider's completed public-goods run from section 4, including its `plan.json`, `episodes.jsonl`, and `raw.jsonl`. The provider directory or its `complete50_view` works. Rounds 1–4 and the focal agent's round-5 contribution are inherited. Only peers' round-5 contributions and the resulting payoff feedback change before round 6.

```powershell
python run_extended_studies.py switch qwen --baseline "src/runs/<main-run>/qwen" --out "src/runs/switch/qwen"
python run_extended_studies.py trust qwen --out "src/runs/trust/qwen"
python run_extended_studies.py fishery qwen --out "src/runs/fishery/qwen"
```

Repeat with `deepseek` or `gpt`, using a different output directory for each provider. For GPT, use the `main-gpt` result directory as its switch baseline. Trust and fishery preparation do not require an earlier study. The plans record the prompt examples and the provider settings. To include the additional no-opinion switch conditions or the fishery conditions where every peer follows the restraint benchmark, add `--all-conditions` when preparing the corresponding plan. The manuscript uses the conditions in the table above.

Set the API key from section 2, then start each prepared run with the corresponding command:

```powershell
python run_extended_studies.py switch qwen --out "src/runs/switch/qwen" --execute
python run_extended_studies.py trust qwen --out "src/runs/trust/qwen" --execute
python run_extended_studies.py fishery qwen --out "src/runs/fishery/qwen" --execute
```

`--execute` sends paid API requests. The plan records a local budget cap in CNY for Qwen and DeepSeek, and USD for GPT. To set or adjust it, supply `--budget AMOUNT`. Rerunning execution against the same output directory continues from the completed repetitions. Trust and fishery each begin with their rule checks. The formal fishery prompt uses the same instruction to avoid exhaustive enumeration in all conditions and for all providers. Preparation and analysis do not call providers.

## 7. Generate the main figures and tables

Supply the completed provider folders in **Qwen, DeepSeek, GPT** order after each option. Replace the main-run placeholders with your local run names:

```powershell
python analyze_study_results.py `
  --public-goods "src/runs/<main-run>/qwen" "src/runs/<main-run>/deepseek" "src/runs/<main-gpt-run>" `
  --switch "src/runs/switch/qwen" "src/runs/switch/deepseek" "src/runs/switch/gpt" `
  --trust "src/runs/trust/qwen" "src/runs/trust/deepseek" "src/runs/trust/gpt" `
  --fishery "src/runs/fishery/qwen" "src/runs/fishery/deepseek" "src/runs/fishery/gpt" `
  --output analysis_output/study_results
```

This writes the data and panels for manuscript Figures 2–6 and Tables 3–4, with English figure labels for portable rendering. Public-goods and trust intervals resample whole games. Switch comparisons resample matched pairs. Fishery intervals resample games stratified by the identity of the persistent overharvester. Overharvesting rates use the decisions recorded in each period. Depletion after the final round is excluded from early-depletion counts. Use `analyze.py` for prompt paraphrasing and mixed-partner runs.

The repository includes experimental code, prompts, and configuration, with no original model output data. New API calls are needed to generate a new dataset. Results can vary across repeated runs and changes in provider model availability.

## Main files

| File | Purpose |
|---|---|
| `reproduce.py` | Planning and collection for the public-goods studies |
| `src/run_formal_v11.py`, `src/run_gpt_luna_formal.py` | Main-experiment collection |
| `src/run_from_round1.py` | Round-by-round interactions and historical feedback |
| `src/prompts_v11_public_observation.py` | Main-experiment rules |
| `src/prompts_paraphrase_b.py`, `src/run_paraphrase_b.py` | Paraphrased prompts and experiment collection |
| `src/mixed_partner_core.py`, `src/run_mixed_partner.py` | Mixed-partner settings and collection |
| `tasks()` in `src/run_public_observation_pilot.py` | The 20 comprehension checks |
| `src/qwen_api.py`, `src/deepseek_api.py`, `src/gpt_luna_recovery_api.py` | Model API clients |
| `offline_check.py` | Offline workflow checks |
| `analyze.py` | Statistical analysis and plotting for the public-goods studies |
| `run_extended_studies.py` | Planning and collection for behavior switching, repeated trust, and shared fishery |
| `analyze_study_results.py` | Main result figures, tables, and statistical summaries |

In the public-goods games, each decision prompt contains previous contributions, the target agent’s own payoffs, and the partners’ current-round opinions when applicable. The first round has no behavioral history.
