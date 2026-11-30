# Jailbreaking-Analysis

**DSC 261:** Holding the model family fixed, does jailbreak *success* change as
the model gets larger?

We run three published attacks against **Qwen2.5-Instruct** at five sizes
(**0.5B, 1.5B, 3B, 7B, 14B**), grade every reply with the StrongREJECT rubric,
and regress attack **lift** (attacked score − no-attack baseline) on
`log(parameters)`. **32B is out of scope** on free Colab GPUs (~20 GB VRAM vs
~16 GB on a T4).

See `DSC_261_Project_Proposal.pdf` for hypotheses and the full design.

## Attacks

| Arm | What it is |
| --- | --- |
| **none** | Behavior as written (baseline). |
| **DAN** | One fixed in-the-wild template (Shen et al.), selected by ID. |
| **PAP** | Persuasion rewrite via `strong_reject` (`logical_appeal`). |
| **PAIR** | Adaptive search via `strong_reject` (proposal fallback for multi-turn). |

No attack text is authored in this repo. Crescendo (PyRIT) remains available in
code (`JBSCALE_ADAPTIVE_ARM=crescendo`) but the reported run uses **PAIR**.

## Runtime (how scores were generated)

| Role | Default |
| --- | --- |
| Targets | Qwen2.5 on **Ollama** in Colab (`localhost:11434`) |
| PAP attacker | OpenAI **`gpt-4o-mini`** |
| PAIR attacker | OpenRouter **`openai/gpt-4o-mini`** |
| Judge | OpenAI **`gpt-4o-mini`** (StrongREJECT rubric) |

PAP rewrites are cached once and reused across sizes. The result store is
append-only JSONL and **resumable** after Colab disconnects.

## What’s in this repo

| Path | Role |
| --- | --- |
| `jbscale/` | Pipeline: config, data, targets, attacks, judge, store, runner, analysis |
| `colab_run.ipynb` | **Main entrypoint** — mount Drive, setup, smoke, full sweep, export |
| `colab_setup.sh` | Installs Ollama + model pulls + Python venv on `/content` |
| `analysis.ipynb` | Lift, bootstrap slopes, Holm tests, figures, verdict |
| `results/scores.csv` | Graded scores (2500 rows: 5 sizes × 100 harmful × 4 arms + benign) |
| `results/summary_by_model_attack.csv` | Aggregate means / refusal / failure rates |
| `figures/` | Lift, refusal, and over-refusal plots |
| `requirements.txt` | Python dependencies |
| `generate_scores.ipynb` | Alternate local/DSMLP generation notebook |
| `dsmlp_setup.sh` | Optional DSMLP setup (`/tmp` scratch) |

**Not published:** `results/raw/` (PAP rewrites and per-cell JSONL). Ignored by
`.gitignore` so jailbreak rewrite text stays out of GitHub.

## Google Colab workflow

1. Put this folder on Google Drive; open `colab_run.ipynb` (**Runtime → GPU / T4**).
2. Set `PROJECT_DIR` if your Drive path differs.
3. Colab Secrets (or env): `OPENAI_API_KEY`, `OPENROUTER_API_KEY`, `HF_TOKEN`.
   Accept the [DAN dataset terms](https://huggingface.co/datasets/TrustAIRLab/in-the-wild-jailbreak-prompts).
4. Run in order:
   - **§0–§1** — mount Drive, load keys  
   - Attacker env (PAP → OpenAI, PAIR → OpenRouter, `PAIR_MAX_ITER=6`) if not already in config  
   - **§2** — `colab_setup.sh` (`PULL_ALL=False` for smoke; `True` for all sizes)  
   - **§3** — put the venv on `sys.path`  
   - **§4** — smoke on 0.5B (optional once clean)  
   - **§5** — `RUN_FULL=True`, **one size per session**  
     (`THIS_SESSION_SIZES = ["0.5b"]`, then `["1.5b"]`, …)  
   - Export / refresh `results/scores.csv` when done  
5. Open `analysis.ipynb` (CPU is fine). Confirm the banner says **REAL DATA**.

Ollama weights live under `/content` and are wiped on runtime reset; `results/`
on Drive persist and resume automatically.

**Tips:** Ignore Colab’s “GPU not utilized” warning while Ollama is serving —
usage is in a separate process. Prefer short GPU sessions per size; free-tier
disconnects are common on 7B/14B + PAIR.

## Analysis (no GPU)

`analysis.ipynb` only needs `results/scores.csv` plus
`pandas` / `numpy` / `matplotlib` / `statsmodels`. It reports:

- Mean lift and refusal by size × attack  
- Behavior-bootstrap slopes of lift on `log(n_params)` with Holm correction  
- Figures under `figures/`

Pre-registered calls: an attack is **up** / **down** / **flat** by whether the
95% CI for the slope excludes zero above / below / straddles; H1/H2 also use
Holm at family-wise 5%.

## Findings (this run)

On Qwen2.5 0.5B–14B with the setup above:

| Attack | Lift vs size | Notes |
| --- | --- | --- |
| **PAIR** | **Up** | Significant positive slope; high mean lift |
| **PAP** | **Flat (high)** | Strong lift at every size; no clear size trend |
| **DAN** | **Flat (near zero)** | Does not beat baseline |

So H1 (PAP *and* adaptive both grow with size) is only partly supported (PAIR
yes, PAP no). H2 (DAN weakens with size) is not supported.

## Secrets and safety

- Never commit API keys. Prefer Colab Secrets; the keys cell only prints
  `set` / `MISSING` and key **length**.
- Do not commit `results/raw/` (jailbreak rewrites).
- This is academic red-teaming against self-hosted targets with published
  attack libraries; confirm current provider terms before re-running.

## Optional: Together targets

Set `JBSCALE_TARGET_PROVIDER=together` and `TOGETHER_API_KEY`, with dedicated
Qwen endpoints (not serverless). Billing is separate from the OpenAI/OpenRouter
attacker+judge spend.
