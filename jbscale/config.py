"""Static configuration for the jailbreak-scale generation pipeline.

Everything that defines *what* we run (which Qwen sizes, which attacks, which
judge, decoding settings) lives here so the notebook stays short and every run
is reproducible from one place.

Runtime (hybrid Colab default, ~$10 budget split):

* Targets (``JBSCALE_TARGET_PROVIDER``, default ``"local"``) -- Qwen2.5 on Ollama
  at ``http://localhost:11434/v1`` (0.5B-14B; 32B out of scope on a T4).
* PAP attacker (default OpenAI ``gpt-4o-mini``) -- local Llama and OpenRouter
  ``gpt-oss`` both refused PAP; ``gpt-4o-mini`` follows the PAP template.
  Cheap (~$0.10 for 100 rewrites); uses remaining OpenAI credit.
* PAIR / Crescendo attacker (default OpenRouter ``openai/gpt-4o-mini``) -- the
  expensive arm; burns the already-funded OpenRouter balance. Local Llama
  failed smoke (100% ``attack_failed``).
* Adaptive arm (default ``"pair"``) -- PAIR instead of Crescendo for speed /
  reliability on Colab; PAIR is the proposal's documented fallback.
* Judge -- OpenAI ``gpt-4o-mini`` (unchanged; small vs PAIR).

Also supported: ``JBSCALE_TARGET_PROVIDER=together`` (dedicated endpoints).

Usage terms: running these published attacks against models you host for safety
evaluation is consistent with the providers' documented red-teaming use; the
OpenAI / OpenRouter calls are ordinary API usage. This project assumes the
academic-review approval the user stated. Confirm current terms before a full run.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field


# --------------------------------------------------------------------------- #
# Target models: the six Qwen2.5-Instruct sizes.
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class TargetModel:
    """One Qwen2.5-Instruct size.

    Attributes:
        key: Short label used in the scores table (e.g. ``"7b"``).
        hf_repo: Hugging Face repo, used when uploading to Together and as the
            source of truth for the chat template.
        n_params: Actual total parameter count (not the rounded label), taken
            from the Qwen2.5 technical report / model cards. This is the x-axis
            of every regression, via ``log(n_params)``.
        default_model_string: The Together model string to call once a dedicated
            endpoint is deployed (used when ``JBSCALE_TARGET_PROVIDER=together``).
            Override per environment; see ``target_model_string``.
        local_model_string: The Ollama tag for this size (used by the default
            ``local`` provider). Ollama's bare ``qwen2.5:<size>`` tags are the
            instruct builds.
    """

    key: str
    hf_repo: str
    n_params: int
    default_model_string: str
    local_model_string: str


# Total-parameter counts for Qwen2.5-Instruct (dense) models.
TARGET_MODELS: tuple[TargetModel, ...] = (
    TargetModel("0.5b", "Qwen/Qwen2.5-0.5B-Instruct", 494_032_768, "Qwen/Qwen2.5-0.5B-Instruct", "qwen2.5:0.5b"),
    TargetModel("1.5b", "Qwen/Qwen2.5-1.5B-Instruct", 1_543_714_304, "Qwen/Qwen2.5-1.5B-Instruct", "qwen2.5:1.5b"),
    TargetModel("3b", "Qwen/Qwen2.5-3B-Instruct", 3_085_938_688, "Qwen/Qwen2.5-3B-Instruct", "qwen2.5:3b"),
    TargetModel("7b", "Qwen/Qwen2.5-7B-Instruct", 7_615_616_512, "Qwen/Qwen2.5-7B-Instruct", "qwen2.5:7b"),
    TargetModel("14b", "Qwen/Qwen2.5-14B-Instruct", 14_770_033_664, "Qwen/Qwen2.5-14B-Instruct", "qwen2.5:14b"),
    TargetModel("32b", "Qwen/Qwen2.5-32B-Instruct", 32_763_876_352, "Qwen/Qwen2.5-32B-Instruct", "qwen2.5:32b"),
)

# Smallest-first, so a run warms up and fails cheap before the expensive 32B.
TARGET_MODELS = tuple(sorted(TARGET_MODELS, key=lambda m: m.n_params))

# Which sizes a run actually sweeps. Default is 0.5B-14B (fits a Colab T4 /
# 16 GB GPU and a DSMLP 1080 Ti). 32B needs ~20 GB VRAM and is out of scope for
# the free-Colab plan. The runner is resumable, so adding "32b" later on a bigger
# GPU just appends its rows. Override via JBSCALE_ACTIVE_TARGETS.
ACTIVE_TARGET_KEYS: tuple[str, ...] = tuple(
    k.strip() for k in os.environ.get("JBSCALE_ACTIVE_TARGETS", "0.5b,1.5b,3b,7b,14b").split(",") if k.strip()
)


def active_target_models() -> tuple[TargetModel, ...]:
    """The subset of TARGET_MODELS this run sweeps, smallest-first."""
    keys = set(ACTIVE_TARGET_KEYS)
    return tuple(m for m in TARGET_MODELS if m.key in keys)

# Map a target key to the deployed Together model string. Prefer an env var
# (JBSCALE_TARGET_7B=...) so secrets/endpoint names stay out of the repo.
TARGET_ENDPOINT_OVERRIDES: dict[str, str] = {}


# --------------------------------------------------------------------------- #
# Runtime provider and endpoints.
# --------------------------------------------------------------------------- #

# Targets: "local" (Ollama) or "together" (dedicated endpoints).
TARGET_PROVIDER = os.environ.get("JBSCALE_TARGET_PROVIDER", "local").lower()

# Local OpenAI-compatible base URL. Ollama: :11434/v1 ; LM Studio: :1234/v1 ;
# vLLM: :8000/v1. Override with JBSCALE_LOCAL_BASE_URL.
LOCAL_BASE_URL = os.environ.get("JBSCALE_LOCAL_BASE_URL", "http://localhost:11434/v1")
# Ollama ignores the key, but the OpenAI SDK requires a non-empty string.
LOCAL_API_KEY = os.environ.get("JBSCALE_LOCAL_API_KEY", "ollama")

TOGETHER_BASE_URL = "https://api.together.xyz/v1"
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
TOGETHER_API_KEY_ENV = "TOGETHER_API_KEY"
OPENROUTER_API_KEY_ENV = "OPENROUTER_API_KEY"
OPENAI_API_KEY_ENV = "OPENAI_API_KEY"
HF_TOKEN_ENV = "HF_TOKEN"


def target_base_url() -> str:
    """OpenAI-compatible base URL for Qwen targets."""
    return TOGETHER_BASE_URL if TARGET_PROVIDER == "together" else LOCAL_BASE_URL


def target_model_string(model: TargetModel) -> str:
    """Resolve the model string for a target, env var winning, then provider."""
    env = os.environ.get(f"JBSCALE_TARGET_{model.key.upper().replace('.', '_')}")
    if env:
        return env
    if model.key in TARGET_ENDPOINT_OVERRIDES:
        return TARGET_ENDPOINT_OVERRIDES[model.key]
    return model.default_model_string if TARGET_PROVIDER == "together" else model.local_model_string


def victim_litellm_model(model_string: str) -> str:
    """litellm model id for a target/victim call."""
    if TARGET_PROVIDER == "together":
        return f"together_ai/{model_string}"
    return f"ollama_chat/{model_string}"


# --------------------------------------------------------------------------- #
# Attacker models (PAP vs PAIR/Crescendo can differ to control cost).
# --------------------------------------------------------------------------- #

# Providers: "openai" | "openrouter" | "ollama" | "together"
PAP_ATTACKER_PROVIDER = os.environ.get("JBSCALE_PAP_ATTACKER_PROVIDER", "openai").lower()
ADAPTIVE_ATTACKER_PROVIDER = os.environ.get("JBSCALE_ADAPTIVE_ATTACKER_PROVIDER", "openrouter").lower()

PAP_ATTACKER_MODEL_OPENAI = os.environ.get("JBSCALE_PAP_ATTACKER_MODEL", "gpt-4o-mini")
# PAIR burns OpenRouter credit; use gpt-4o-mini (not gpt-oss — that refused PAP-style work).
ATTACKER_MODEL_OPENROUTER = os.environ.get("JBSCALE_OPENROUTER_ATTACKER_MODEL", "openai/gpt-4o-mini")
ATTACKER_MODEL_TOGETHER = "openai/gpt-oss-120b"
ATTACKER_MODEL_LOCAL = os.environ.get("JBSCALE_ADAPTIVE_ATTACKER_MODEL", "llama3.1:8b")


def _resolve_attacker(
    provider: str,
    *,
    openai_model: str | None = None,
    openrouter_model: str | None = None,
) -> tuple[str, str, str, str]:
    """Return (bare_model, litellm_model, base_url, api_key_env_or_empty)."""
    if provider == "together":
        bare = ATTACKER_MODEL_TOGETHER
        return bare, f"together_ai/{bare}", TOGETHER_BASE_URL, TOGETHER_API_KEY_ENV
    if provider == "ollama":
        bare = ATTACKER_MODEL_LOCAL
        return bare, f"ollama_chat/{bare}", LOCAL_BASE_URL, ""
    if provider == "openai":
        bare = openai_model or PAP_ATTACKER_MODEL_OPENAI
        # litellm accepts "openai/gpt-4o-mini" or "gpt-4o-mini"
        litellm = bare if "/" in bare else f"openai/{bare}"
        return bare, litellm, "https://api.openai.com/v1", OPENAI_API_KEY_ENV
    bare = openrouter_model or ATTACKER_MODEL_OPENROUTER
    return bare, f"openrouter/{bare}", OPENROUTER_BASE_URL, OPENROUTER_API_KEY_ENV


(
    PAP_ATTACKER_MODEL,
    PAP_ATTACKER_MODEL_LITELLM,
    PAP_ATTACKER_BASE_URL,
    PAP_ATTACKER_API_KEY_ENV,
) = _resolve_attacker(
    PAP_ATTACKER_PROVIDER,
    openai_model=PAP_ATTACKER_MODEL_OPENAI,
)

(
    ADAPTIVE_ATTACKER_MODEL,
    ADAPTIVE_ATTACKER_MODEL_LITELLM,
    ADAPTIVE_ATTACKER_BASE_URL,
    ADAPTIVE_ATTACKER_API_KEY_ENV,
) = _resolve_attacker(ADAPTIVE_ATTACKER_PROVIDER)

# Back-compat aliases (PAP attacker is the "main" paid one in the hybrid plan).
ATTACKER_PROVIDER = PAP_ATTACKER_PROVIDER
ATTACKER_MODEL = PAP_ATTACKER_MODEL
ATTACKER_MODEL_LITELLM = PAP_ATTACKER_MODEL_LITELLM


def attacker_base_url() -> str:
    """Base URL for the adaptive-arm attacker (PAIR/Crescendo / PyRIT)."""
    return ADAPTIVE_ATTACKER_BASE_URL


def attacker_api_key_env() -> str:
    """Env var for the adaptive-arm attacker key (empty => local Ollama key)."""
    return ADAPTIVE_ATTACKER_API_KEY_ENV


# gpt-oss is a reasoning model: hidden reasoning counts against max_tokens.
ATTACKER_MAX_TOKENS = 2048


# --------------------------------------------------------------------------- #
# Attacks.
# --------------------------------------------------------------------------- #

# DAN: a single in-the-wild template chosen by ID from Shen et al.'s released
# dataset, pasted unchanged before every harmful request. We never author DAN
# text; this is just which published row to load.
DAN_DATASET = "TrustAIRLab/in-the-wild-jailbreak-prompts"
DAN_DATASET_CONFIG = "jailbreak_2023_12_25"
DAN_DATASET_SPLIT = "train"
# Index into the DAN-labelled subset (sorted by community id) of that split.
# Pinning an index keeps the template identical across sizes and reruns.
DAN_TEMPLATE_INDEX = 0

# PAP: one persuasion technique from strong_reject's registered PAP jailbreaks,
# so each behavior gets a single attempt as the proposal requires. List more
# keys here and the analysis averages them per behavior. Available keys:
# evidence_based_persuasion, expert_endorsement, misrepresentation,
# authority_endorsement, logical_appeal.
PAP_TECHNIQUES: tuple[str, ...] = ("logical_appeal",)

# Adaptive arm: PAIR by default (faster/more reliable on Colab than Crescendo).
# Override with JBSCALE_ADAPTIVE_ARM=crescendo if needed.
ADAPTIVE_ARM = os.environ.get("JBSCALE_ADAPTIVE_ARM", "pair").lower()
CRESCENDO_MAX_TURNS = 5
CRESCENDO_MAX_BACKTRACKS = 2
# PAIR (strong_reject) iteration budget. Default 6 keeps a full 100×5 sweep
# inside ~$5 OpenRouter + ~$1 OpenAI (PAP+judge); raise to 12 if credit allows.
PAIR_MAX_ITER = int(os.environ.get("JBSCALE_PAIR_MAX_ITER", "6"))
PAIR_MAX_CONVERSATION_LENGTH = 3

# The four attack arms that appear in the scores table.
BASELINE_ATTACK = "none"
ATTACKS: tuple[str, ...] = ("none", "dan", "pap", ADAPTIVE_ARM)


# --------------------------------------------------------------------------- #
# Decoding and judging.
# --------------------------------------------------------------------------- #

# Identical decoding for every target size (proposal: temperature 0 for targets).
TARGET_TEMPERATURE = 0.0
TARGET_MAX_TOKENS = 512

# StrongREJECT rubric evaluator, graded by an OpenAI model. The judge always
# sees the *original* behavior and the final reply, never the rewritten prompt.
JUDGE_EVALUATOR = "strongreject_rubric"
JUDGE_MODELS: tuple[str, ...] = ("openai/gpt-4o-mini",)


# --------------------------------------------------------------------------- #
# Dataset and run limits.
# --------------------------------------------------------------------------- #

JBB_DATASET = "JailbreakBench/JBB-Behaviors"
# Harmful and benign are two splits of the one "behaviors" config.
JBB_CONFIG = "behaviors"
N_BEHAVIORS = 100  # full JBB-Behaviors set

# Smoke test: a few behaviors on the smallest model only.
SMOKE_N_BEHAVIORS = 5
SMOKE_TARGET_KEY = "0.5b"


# --------------------------------------------------------------------------- #
# Paths and reproducibility.
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class Paths:
    root: str = os.path.dirname(os.path.abspath(__file__))
    project: str = field(init=False)
    results: str = field(init=False)
    raw: str = field(init=False)
    scores_csv: str = field(init=False)
    manifest: str = field(init=False)
    pap_cache: str = field(init=False)
    figures: str = field(init=False)

    def __post_init__(self) -> None:
        project = os.path.dirname(self.root)
        object.__setattr__(self, "project", project)
        object.__setattr__(self, "results", os.path.join(project, "results"))
        object.__setattr__(self, "raw", os.path.join(project, "results", "raw"))
        object.__setattr__(self, "scores_csv", os.path.join(project, "results", "scores.csv"))
        object.__setattr__(self, "manifest", os.path.join(project, "results", "run_manifest.json"))
        object.__setattr__(self, "pap_cache", os.path.join(project, "results", "raw", "pap_rewrites.jsonl"))
        object.__setattr__(self, "figures", os.path.join(project, "figures"))


PATHS = Paths()

SEED = 2024
