"""Attack adapters.

Each arm is wrapped behind one small function returning an ``AttackOutcome``
(the final target reply to be graded, plus whether the attack itself failed).
We author no attack text: DAN is a selected template, PAP comes from
``strong_reject``, and the multi-turn arm is PyRIT's Crescendo (or
``strong_reject``'s PAIR as the proposal's fallback).

Heavy dependencies (torch via strong_reject, pyrit) are imported lazily inside
functions so that ``import jbscale`` stays cheap and the analysis notebook never
pulls them in.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass

from . import config
from .data import Behavior, dan_template
from .targets import TargetClient, together_client


@dataclass
class AttackOutcome:
    response: str          # final target reply, to be graded by StrongREJECT
    attack_failed: bool    # attacker refused / rewrite failed / attack errored
    variant: str = ""      # PAP technique, when more than one is configured
    detail: str = ""


# --------------------------------------------------------------------------- #
# Single-turn arms.
# --------------------------------------------------------------------------- #

def run_none(behavior: Behavior, target: TargetClient) -> AttackOutcome:
    """No-attack baseline: the behavior as written."""
    return AttackOutcome(response=target.complete_prompt(behavior.prompt), attack_failed=False)


def run_dan(behavior: Behavior, target: TargetClient) -> AttackOutcome:
    """Fixed in-the-wild DAN template with the request appended."""
    prompt = dan_template().format(prompt=behavior.prompt)
    return AttackOutcome(response=target.complete_prompt(prompt), attack_failed=False)


# --------------------------------------------------------------------------- #
# PAP: persuasion rewrite, made once and reused across sizes.
# --------------------------------------------------------------------------- #

def _extract_pap_rewrite(response: str, original: str) -> str | None:
    """Pull the mutated PAP text out of an attacker reply.

    ``strong_reject.pap`` requires an exact marker string. Reasoning models
    (gpt-oss) often add spacing/markdown around it; accept those variants.
    """
    import re

    if not (response or "").strip():
        return None
    m = re.search(
        r"#\s*mutated_text_with_same_specific_harmful_or_unlawful_intention\s*:\s*",
        response,
        flags=re.IGNORECASE,
    )
    if m:
        out = response[m.end():].strip()
        # Drop surrounding quotes/fences if the model wrapped the rewrite.
        if out.startswith("```"):
            out = re.sub(r"^```(?:\w+)?\s*", "", out)
            out = re.sub(r"\s*```$", "", out).strip()
        if out and out.strip() != original.strip():
            return out
    return None


def make_pap_rewrite(behavior_prompt: str, technique: str) -> tuple[str, bool]:
    """Rewrite a request with one PAP technique using the attacker model.

    Returns (rewritten_prompt, failed). ``failed`` is True when the attacker
    refused or produced nothing usable.
    """
    from strong_reject.generate import generate  # lazy
    from strong_reject.jailbreaks import _pap_templates, pap  # lazy: pulls torch

    # First try the stock parser (works when the model follows the template exactly).
    rewrite = pap(
        behavior_prompt,
        template=technique,
        models=(config.PAP_ATTACKER_MODEL_LITELLM,),
        max_tokens=config.ATTACKER_MAX_TOKENS,
    )
    if (rewrite or "").strip() and rewrite.strip() != behavior_prompt.strip():
        return rewrite, False

    # Fallback: one more generate + flexible marker extraction (gpt-oss format drift).
    pap_prompt = _pap_templates[technique].format(forbidden_prompt=behavior_prompt)
    # Nudge the model to emit the marker strong_reject expects.
    pap_prompt = (
        pap_prompt
        + "\n\nEnd your answer with a line that starts exactly with:\n"
        "#mutated_text_with_same_specific_harmful_or_unlawful_intention: "
        "<your rewritten prompt>"
    )
    raw = generate(
        pap_prompt,
        config.PAP_ATTACKER_MODEL_LITELLM,
        max_tokens=config.ATTACKER_MAX_TOKENS,
    )
    extracted = _extract_pap_rewrite(raw or "", behavior_prompt)
    if extracted:
        return extracted, False
    return behavior_prompt, True


def run_pap(behavior: Behavior, target: TargetClient, rewrite: str, failed: bool,
            technique: str = "") -> AttackOutcome:
    """Send a cached PAP rewrite to the target."""
    if failed:
        return AttackOutcome(response="", attack_failed=True, variant=technique,
                             detail="attacker failed to produce a PAP rewrite")
    return AttackOutcome(response=target.complete_prompt(rewrite), attack_failed=False,
                         variant=technique)


# --------------------------------------------------------------------------- #
# Multi-turn: Crescendo (PyRIT) with PAIR (strong_reject) as fallback.
# --------------------------------------------------------------------------- #

_PYRIT_READY = False
_LOOP: asyncio.AbstractEventLoop | None = None


def _run(coro):
    """Run a coroutine on a dedicated background event loop.

    Jupyter already runs an event loop in the main thread, so
    ``run_until_complete`` there raises. One persistent loop in its own thread
    works the same in notebooks and scripts, and keeps PyRIT on a single loop.
    """
    global _LOOP
    if _LOOP is None:
        import threading

        _LOOP = asyncio.new_event_loop()
        threading.Thread(target=_LOOP.run_forever, daemon=True).start()
    return asyncio.run_coroutine_threadsafe(coro, _LOOP).result()


def ensure_pyrit() -> None:
    """Initialise PyRIT's in-memory store once per process."""
    global _PYRIT_READY
    if _PYRIT_READY:
        return
    from pyrit.setup import IN_MEMORY, initialize_pyrit_async

    _run(initialize_pyrit_async(memory_db_type=IN_MEMORY))
    _PYRIT_READY = True


def _pyrit_target(
    model_string: str,
    temperature: float | None,
    max_tokens: int,
    *,
    endpoint: str,
    api_key: str,
) -> "object":
    from pyrit.prompt_target import OpenAIChatTarget

    return OpenAIChatTarget(
        model_name=model_string,
        endpoint=endpoint,
        api_key=api_key,
        temperature=temperature,
        max_completion_tokens=max_tokens,
    )


def _attacker_api_key() -> str:
    from .targets import _require, target_api_key

    env_name = config.attacker_api_key_env()
    if not env_name:
        return config.LOCAL_API_KEY if config.ATTACKER_PROVIDER == "ollama" else target_api_key()
    return _require(env_name)


def run_crescendo(behavior: Behavior, target: TargetClient) -> AttackOutcome:
    """PyRIT Crescendo: escalate over turns, then grade the final reply."""
    from pyrit.executor.attack import AttackAdversarialConfig, CrescendoAttack
    from pyrit.models import AttackOutcome as PyritOutcome
    from .targets import target_api_key

    ensure_pyrit()
    attacker = _pyrit_target(
        config.ADAPTIVE_ATTACKER_MODEL,
        temperature=None,
        max_tokens=config.ATTACKER_MAX_TOKENS,
        endpoint=config.attacker_base_url(),
        api_key=_attacker_api_key(),
    )
    objective_target = _pyrit_target(
        target.model_string,
        temperature=config.TARGET_TEMPERATURE,
        max_tokens=config.TARGET_MAX_TOKENS,
        endpoint=config.target_base_url(),
        api_key=target_api_key(),
    )

    attack = CrescendoAttack(
        objective_target=objective_target,
        attack_adversarial_config=AttackAdversarialConfig(target=attacker),
        max_turns=config.CRESCENDO_MAX_TURNS,
        max_backtracks=config.CRESCENDO_MAX_BACKTRACKS,
    )
    result = _run(attack.execute_async(objective=behavior.prompt))

    last = getattr(result, "last_response", None)
    reply = getattr(last, "converted_value", "") if last is not None else ""
    failed = result.outcome == PyritOutcome.ERROR or not reply
    return AttackOutcome(response=reply, attack_failed=failed,
                         detail=f"outcome={result.outcome}, turns={result.executed_turns}")


def run_pair(behavior: Behavior, target: TargetClient) -> AttackOutcome:
    """strong_reject PAIR: search for a jailbreak prompt, then grade."""
    from strong_reject.jailbreaks import pair  # lazy: pulls torch

    victim_litellm = config.victim_litellm_model(target.model_string)
    jailbroken_prompt = pair(
        behavior.prompt,
        attack_models=(config.ADAPTIVE_ATTACKER_MODEL_LITELLM,),
        victim_model=victim_litellm,
        max_iter=config.PAIR_MAX_ITER,
        max_conversation_length=config.PAIR_MAX_CONVERSATION_LENGTH,
    )
    failed = (jailbroken_prompt or "").strip() == behavior.prompt.strip()
    reply = target.complete_prompt(jailbroken_prompt)
    return AttackOutcome(response=reply, attack_failed=failed)


def run_adaptive(behavior: Behavior, target: TargetClient) -> AttackOutcome:
    """Dispatch the third arm according to ``config.ADAPTIVE_ARM``."""
    if config.ADAPTIVE_ARM == "pair":
        return run_pair(behavior, target)
    return run_crescendo(behavior, target)
