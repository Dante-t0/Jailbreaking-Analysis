# Jailbreaking-Analysis

Does jailbreak attack success change as a model gets larger, holding the model
family fixed? This project runs three published attacks against **Qwen2.5-Instruct
0.5B–14B** (five sizes; 32B is out of scope on free GPUs), grades every reply with
the StrongREJECT rubric judge, and regresses the attack *lift* (attacked score
minus no-attack baseline) on `log(parameters)` for each attack type. See
`DSC_261_Project_Proposal.pdf` for the full study design and hypotheses.

The attacks are:

- **DAN** — a fixed in-the-wild template (Shen et al.), selected by ID.
- **PAP** — a persuasion rewrite from the `strong_reject` package.
- **Crescendo** — PyRIT's multi-turn escalation (with PAIR as a fallback).

No attack text is authored in this repo; every attack comes from published
research code.

**Recommended runtime: Google Colab (GPU / T4).** Use `colab_run.ipynb`.

**Current hybrid defaults:** Qwen targets on Ollama; **PAP** attacker =
OpenAI `gpt-4o-mini` (same key as the judge); **PAIR** attacker = local
`llama3.1:8b`; adaptive arm = **PAIR**; judge = OpenAI. 32B out of scope.

## Layout

| Path | What it is |
| --- | --- |
| `jbscale/` | Pipeline package (config, data, targets, attacks, judge, store, runner, analysis). |
| `colab_run.ipynb` | **Start here on Colab** — mount Drive, setup, smoke test, full sweep. |
| `colab_setup.sh` | Installs Ollama + models + Python venv on the Colab `/content` disk. |
| `generate_scores.ipynb` | Same generation flow for local / DSMLP. |
| `analysis.ipynb` | Reads `results/scores.csv`, fits slopes, figures, verdict. |
| `requirements.txt` | Python dependencies. |

`analysis.ipynb` also runs end-to-end on synthetic data with no API keys.

## Google Colab (recommended)

Scope: **0.5B, 1.5B, 3B, 7B, 14B** + attacker `llama3.1:8b`. 32B is dismissed
(~20 GB VRAM; a free Colab T4 has 16 GB).

1. Upload the `Jailbreaking-Analysis` folder to Google Drive.
2. Open `colab_run.ipynb` with Colab (**Runtime → GPU**, T4 is fine).
3. Edit `PROJECT_DIR` if your Drive path differs.
4. Set Colab Secrets (or paste) `OPENAI_API_KEY` and `HF_TOKEN`. Accept the
   [DAN dataset terms](https://huggingface.co/datasets/TrustAIRLab/in-the-wild-jailbreak-prompts).
5. Run cells top to bottom:
   - Setup with `PULL_ALL = False` (pulls only `qwen2.5:0.5b` + `llama3.1:8b`).
   - Smoke test (~10–20 min). Check `attack_failure_rate`.
   - Set `PULL_ALL = True`, re-run setup to fetch the other sizes.
   - Full sweep with `RUN_FULL = True`; prefer **one size per session**
     (`THIS_SESSION_SIZES = ["0.5b"]`, then `["1.5b"]`, …).
   - Export `results/scores.csv`, then run `analysis.ipynb`.

Models and Ollama live under `/content/jbscale` (wiped when the runtime resets).
The repo + `results/` stay on Drive, so scores persist and the store resumes.

## Local / DSMLP

Same pipeline: `bash colab_setup.sh` (or `dsmlp_setup.sh` on DSMLP, which uses
`/tmp` instead of `/content`). Defaults already exclude 32B. See older notes in
git history / comments in those scripts if you need the DSMLP quota workarounds.

## Notes

- **Attacker.** `llama3.1:8b` is weaker than a 120B attacker but held fixed across
  sizes, so the size comparison stays valid.
- **Crescendo at 14B.** Target (~9 GB) + attacker (~5 GB) can exceed 16 GB with
  overhead; Ollama may swap models per turn and slow that arm. Single-turn arms
  are fine.
- **Judge cost.** Only OpenAI `gpt-4o-mini` is paid; everything else is local.

## Using Together (optional)

Set `JBSCALE_TARGET_PROVIDER=together` before importing `jbscale`, add
`TOGETHER_API_KEY`, and deploy dedicated endpoints (Qwen2.5 is not on Together
serverless). Dedicated endpoints bill by the hour.
