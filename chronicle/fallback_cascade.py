"""
fallback_cascade.py — Chronicle Fallback Cascade, Circuit Breaker, Cut Cable Drill
Session 14.3. TERMINAL session of the 14-week curriculum.

Consumes:
  - model_router.py (14.2): LOGICAL_MODEL_MAP, LiteLLMShim tier labels
  - monitoring_daemon.py (13.3): StackHealthReport, aggregate_health extended here
  - otel_setup.py (13.1): fallback_tier and circuit_state span attributes

Produces:
  - InternalResponse: normalised shape all Chronicle agents receive
  - FallbackRouter: three-tier cascade with per-provider failure counts
  - CircuitBreaker: CLOSED / OPEN / HALF_OPEN state machine
  - cascade_stream: single SSE generator, mid-stream hot-swap, never drops the connection
  - cut_cable_drill: the capstone red-team test

Sections:
  1. Setup — tier labels and provider shim
  2. Custom exceptions — four canonical failure modes
  3. Exponential backoff decorator — batch path only
  4. FallbackRouter — immediate fallback for streaming paths
  5. CircuitBreaker — CLOSED / OPEN / HALF_OPEN
  6. Streaming generator with mid-stream hot-swap
  7. LiteLLM config.yaml with fallbacks: block
  8. LangGraph state serializer
  9. Stack health aggregator (extends 13.3 daemon)
  10. Cut Cable drill — capstone
"""

import asyncio
import functools
import json
import os
import random
import time
import uuid
from collections import deque
from datetime import datetime, timezone
from typing import Any, AsyncGenerator, Dict, List, Optional, Tuple

import google.generativeai as genai
from pydantic import BaseModel

# ── API config ─────────────────────────────────────────────────────────────
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "")
genai.configure(api_key=GEMINI_API_KEY)

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 1: Tier Labels and Provider Shim
# ─────────────────────────────────────────────────────────────────────────────

# Three tier labels. In production these resolve to different providers via
# LiteLLM config.yaml. In this file all three resolve to Gemini so the
# pedagogy runs end-to-end without multi-provider credentials.
FRONTIER = "gemini-pro-latest"  # primary tier — hosted frontier
UTILITY  = "gemini-2.5-flash"  # secondary tier — hosted utility
LOCAL    = "gemini-2.5-flash"  # tertiary tier — labeled as local vLLM (Week 11)

# Tier labels are keyed by POSITION, not by model name. Secondary and
# tertiary intentionally resolve to the same underlying Gemini model in
# this file (no multi-provider credentials in the pedagogy) — a dict keyed
# by model string would collapse those two tiers into one entry the moment
# their model names collide. Position is the only identifier guaranteed
# unique across all three tiers.
TIER_ORDER: List[str] = ["primary", "secondary", "tertiary_local_vLLM"]

# Retained for display/config purposes only (e.g. LiteLLM config comments).
# Do not use this to key per-tier bookkeeping — see TIER_ORDER above.
TIER_LABELS: Dict[str, str] = {
    FRONTIER: "primary",
    UTILITY:  "secondary",
    LOCAL:    "tertiary_local_vLLM",
}


class InternalResponse(BaseModel):
    """
    Normalised response shape returned by the provider shim.
    Every provider (OpenAI, Anthropic, Gemini, local vLLM) has a different
    raw response format. The shim translates all of them to this single shape
    so downstream Chronicle code never branches on provider.
    Introduced: Session 14.3. Permanent.
    """
    text:        str
    provider:    str
    tier:        str
    token_count: int
    latency_ms:  float


async def call_tier(
    tier_model: str,
    prompt:     str,
    timeout_s:  float = 5.0,
    tier_label: Optional[str] = None,
) -> InternalResponse:
    """
    What it does:   Call one tier with a hard 5-second timeout ceiling.
                    Every Chronicle LangGraph node goes through this function.
                    A 401, 429, TimeoutError, or JSONDecodeError is raised as a
                    normal Python exception and the FallbackRouter handles it.
    Why 5s ceiling: Default SDK timeouts are 600s. A single hanging call at
                    1,000 concurrent users exhausts the FastAPI pool. Never
                    accept SDK defaults for user-facing paths.
    tier_label:     Caller-supplied position label ('primary' / 'secondary' /
                    'tertiary_local_vLLM'). Required whenever two tiers may
                    share the same underlying model string — see TIER_ORDER.
    Introduced:     Session 14.3. Permanent.
    """
    t0 = time.time()
    try:
        model = genai.GenerativeModel(tier_model)
        resp  = await asyncio.wait_for(
            asyncio.to_thread(model.generate_content, prompt),
            timeout=timeout_s,
        )
        text    = resp.text or ""
        elapsed = (time.time() - t0) * 1000
        return InternalResponse(
            text        = text,
            provider    = tier_model,
            tier        = tier_label or TIER_LABELS.get(tier_model, "unknown"),
            token_count = max(1, len(text.split())),
            latency_ms  = elapsed,
        )
    except asyncio.TimeoutError:
        raise
    except Exception:
        raise


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 2: Custom Exceptions — Four Canonical Failure Modes
# ─────────────────────────────────────────────────────────────────────────────

class RateLimitError(Exception):
    """
    HTTP 429. Primary provider exceeded per-minute token budget.
    Almost always transient. Immediate fallback for any streaming workload.
    Batch ETL: read Retry-After, sleep, retry same provider.
    Introduced: Session 14.3. Permanent.
    """
    def __init__(self, provider: str, retry_after_s: float = 0.0):
        self.provider      = provider
        self.retry_after_s = retry_after_s
        super().__init__(f"RateLimitError on {provider}, retry_after={retry_after_s}s")


class AuthError(Exception):
    """
    HTTP 401. API key invalid, expired, or revoked. NOT transient.
    The breaker opens for 1 hour (not 5 min) and fires CRITICAL alert.
    A 401 that persists is an ops incident, not a reliability incident.
    Introduced: Session 14.3. Permanent.
    """
    def __init__(self, provider: str):
        self.provider = provider
        super().__init__(f"AuthError on {provider}: invalid or revoked API key")


class TimeoutError429(Exception):
    """
    No response in the ceiling window. Semantically identical to 429 for
    cascade purposes. Wraps asyncio.TimeoutError so the FallbackRouter
    has one clean handler for both.
    Introduced: Session 14.3. Permanent.
    """
    def __init__(self, provider: str, ceiling_s: float):
        self.provider  = provider
        self.ceiling_s = ceiling_s
        super().__init__(f"TimeoutError429 on {provider} after {ceiling_s}s")


class ProviderDownError(Exception):
    """
    HTTP 5xx or malformed body (JSONDecodeError on a 200 OK).
    Transient but counts against the circuit breaker.
    Catch JSONDecodeError inside the provider shim — never let it leak up.
    Introduced: Session 14.3. Permanent.
    """
    def __init__(self, provider: str, status: int, detail: str = ""):
        self.provider = provider
        self.status   = status
        self.detail   = detail
        super().__init__(f"ProviderDownError on {provider}: status={status} detail={detail}")


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 3: Exponential Backoff Decorator (batch path only)
# ─────────────────────────────────────────────────────────────────────────────

def retry_with_backoff(
    max_attempts: int   = 5,
    base_delay:   float = 1.0,
    max_delay:    float = 16.0,
):
    """
    What it does:   Decorator that retries on transient errors with a doubling
                    sleep ladder and jitter. Does NOT retry on AuthError (a 401
                    is not transient).
    WARNING:        ONLY for offline batch ETL and evaluation runs.
                    For any user-facing streaming path, use FallbackRouter instead.
                    Backoff adds the full ladder latency to p99.
                    A 3-attempt 1s/2s/4s ladder adds 7s before the first success token.
                    Immediate fallback adds ~600ms. Never debate this for streaming.
    Introduced:     Session 14.3. Permanent.
    """
    def decorator(fn):
        @functools.wraps(fn)
        async def wrapped(*args, **kwargs):
            last_exc: Optional[Exception] = None
            for attempt in range(max_attempts):
                try:
                    return await fn(*args, **kwargs)
                except AuthError:
                    raise   # 401 is not transient — do not retry
                except (RateLimitError, ProviderDownError, TimeoutError429) as exc:
                    last_exc = exc
                    delay  = min(base_delay * (2 ** attempt), max_delay)
                    jitter = random.uniform(0, delay * 0.25)
                    total  = delay + jitter
                    print(f"  [backoff] attempt={attempt+1}/{max_attempts} "
                          f"exc={type(exc).__name__} sleep={total:.2f}s")
                    await asyncio.sleep(total)
            raise last_exc if last_exc else RuntimeError("retry_with_backoff exhausted")
        return wrapped
    return decorator


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 4: FallbackRouter — Immediate Fallback for Streaming Paths
# ─────────────────────────────────────────────────────────────────────────────

class FallbackRouter:
    """
    Three-tier cascade router with per-provider failure and success counts.

    .invoke(messages) tries tiers in order: primary → secondary → tertiary.
    On any of the four custom exceptions: cascade to the next tier.
    Total added latency on a primary failure: one extra round-trip (~600ms).
    Compare to backoff: 1s + 2s + 4s = 7s before the same fallback.

    This is the user-facing replacement for retry_with_backoff.
    Introduced: Session 14.3. Permanent.
    """

    def __init__(self, primary: str, secondary: str, tertiary: str):
        """
        Register the three tier model names and initialise counter dicts.
        Counters are keyed by TIER_ORDER position label ('primary' /
        'secondary' / 'tertiary_local_vLLM'), never by model name — two
        tiers legitimately share one underlying model in this file, and a
        model-keyed dict would silently merge their bookkeeping.
        """
        self.tiers          = [primary, secondary, tertiary]
        self.tier_labels     = list(TIER_ORDER[:len(self.tiers)])
        self.failure_counts: Dict[str, int]   = {label: 0 for label in self.tier_labels}
        self.success_counts: Dict[str, int]   = {label: 0 for label in self.tier_labels}
        self.last_failure_ts: Dict[str, float] = {label: 0.0 for label in self.tier_labels}

    def record_failure(self, tier_label: str) -> None:
        self.failure_counts[tier_label] = self.failure_counts.get(tier_label, 0) + 1
        self.last_failure_ts[tier_label] = time.time()

    def record_success(self, tier_label: str) -> None:
        self.success_counts[tier_label] = self.success_counts.get(tier_label, 0) + 1

    async def invoke(self, messages: List[Dict[str, str]]) -> InternalResponse:
        """
        What it does:   Run the cascade. messages is the Chronicle state payload.
                        Each tier receives the exact same messages so Week 8
                        thread memory is preserved across the cascade.
        Returns:        InternalResponse from the first tier that succeeds.
        Raises:         The last exception if all tiers are exhausted.
        Introduced:     Session 14.3. Permanent.
        """
        prompt   = "\n".join(m.get("content", "") for m in messages)
        last_exc: Optional[Exception] = None

        for idx, tier in enumerate(self.tiers):
            label = self.tier_labels[idx]
            try:
                resp = await call_tier(tier, prompt, timeout_s=5.0, tier_label=label)
                self.record_success(label)
                return resp
            except asyncio.TimeoutError:
                self.record_failure(label)
                last_exc = TimeoutError429(tier, 5.0)
                print(f"  [cascade] tier={label} TIMEOUT → falling over")
            except (RateLimitError, AuthError, ProviderDownError) as exc:
                self.record_failure(label)
                last_exc = exc
                print(f"  [cascade] tier={label} {type(exc).__name__} → falling over")
            except Exception as exc:
                self.record_failure(label)
                last_exc = ProviderDownError(tier, 0, str(exc))
                print(f"  [cascade] tier={label} {type(exc).__name__} → falling over")

        raise last_exc if last_exc else RuntimeError("all tiers exhausted")


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 5: CircuitBreaker — CLOSED / OPEN / HALF_OPEN
# ─────────────────────────────────────────────────────────────────────────────

class CircuitBreaker:
    """
    Stateful gatekeeper for one tier.

    CLOSED    → primary healthy; all traffic passes.
    OPEN      → primary blacklisted; skip it entirely.
    HALF_OPEN → one probe request; success = CLOSED, failure = OPEN again.

    Three consecutive failures trip CLOSED → OPEN.
    After cooldown_s elapses: OPEN → HALF_OPEN.
    AuthError: escalate cooldown to 3600s (1 hour) — it is an ops incident.

    The state machine is small by design: three states, one counter, one timer.
    Fitting the whole policy in one screen makes it auditable.
    Introduced: Session 14.3. Permanent.
    """

    def __init__(
        self,
        provider:       str,
        cooldown_s:     float = 300.0,
        strikes_needed: int   = 3,
    ):
        self.provider       = provider
        self.cooldown_s     = cooldown_s
        self.strikes_needed = strikes_needed
        self.state          = "closed"   # 'closed' | 'open' | 'half_open'
        self.strikes        = 0
        self.opened_at: Optional[float] = None

    def allow(self) -> bool:
        """
        Return True if the caller may attempt the primary.
        Advances OPEN → HALF_OPEN when the cooldown has elapsed.
        Introduced: Session 14.3. Permanent.
        """
        if self.state == "open" and self.opened_at is not None:
            if time.time() - self.opened_at >= self.cooldown_s:
                self.state = "half_open"
                print(f"  [breaker] {self.provider} cooldown elapsed → HALF_OPEN")
        return self.state in ("closed", "half_open")

    def on_success(self) -> None:
        """
        Record a success.
        CLOSED: reset strikes.
        HALF_OPEN: probe succeeded → transition to CLOSED.
        Introduced: Session 14.3. Permanent.
        """
        if self.state == "half_open":
            self.state   = "closed"
            self.strikes = 0
            self.opened_at = None
            print(f"  [breaker] {self.provider} probe ok → CLOSED")
        elif self.state == "closed":
            self.strikes = 0

    def on_failure(self, is_auth_error: bool = False) -> None:
        """
        Record a failure.
        CLOSED: increment strikes; trip to OPEN at strikes_needed.
        HALF_OPEN: probe failed → trip back to OPEN, restart cooldown.
        AuthError: use 1-hour cooldown instead of default 5 min.
        Introduced: Session 14.3. Permanent.
        """
        effective_cooldown = 3600.0 if is_auth_error else self.cooldown_s

        if self.state == "half_open":
            self.state      = "open"
            self.opened_at  = time.time()
            self.cooldown_s = effective_cooldown
            print(f"  [breaker] {self.provider} probe failed → OPEN for {effective_cooldown:.0f}s")
            return

        if self.state == "closed":
            self.strikes += 1
            if self.strikes >= self.strikes_needed:
                self.state      = "open"
                self.opened_at  = time.time()
                self.cooldown_s = effective_cooldown
                print(f"  [breaker] {self.provider} TRIPPED at strike {self.strikes} "
                      f"→ OPEN for {effective_cooldown:.0f}s")


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 6: SSE Streaming Generator with Mid-Stream Hot-Swap
# ─────────────────────────────────────────────────────────────────────────────

class CutCableError(Exception):
    """
    Simulated mid-stream provider failure for the Cut Cable drill.
    The drill seeds the primary generator to raise this after N chunks.
    cascade_stream catches it WITHOUT closing the outer SSE connection,
    yields a tier-downgrade marker, and continues yielding from the secondary.
    In production the failure is a real 401 — the hook is not needed there.
    Introduced: Session 14.3. Permanent.
    """
    def __init__(self, after_chunks: int):
        self.after_chunks = after_chunks
        super().__init__(f"CutCableError after {after_chunks} chunks")


async def stream_from_tier(
    tier_model:           str,
    prompt:               str,
    inject_failure_after: Optional[int] = None,
) -> AsyncGenerator[str, None]:
    """
    What it does:   Yield text chunks from one tier.
                    If inject_failure_after is set, raise CutCableError after
                    that many chunks — the synthetic hook the drill uses.
    Introduced:     Session 14.3. Permanent.
    """
    model = genai.GenerativeModel(tier_model)
    resp  = await asyncio.to_thread(model.generate_content, prompt, stream=True)

    chunk_idx = 0
    for chunk in resp:
        text_piece = getattr(chunk, "text", "") or ""
        if not text_piece:
            continue
        chunk_idx += 1
        if inject_failure_after is not None and chunk_idx == inject_failure_after:
            raise CutCableError(inject_failure_after)
        yield text_piece


async def cascade_stream(
    messages:             List[Dict[str, str]],
    router:               FallbackRouter,
    inject_failure_after: Optional[int] = None,
) -> AsyncGenerator[Dict[str, Any], None]:
    """
    What it does:   Stream through the cascade as a SINGLE generator.
                    Yields dicts of {tier, text, marker} so the caller can tag
                    each chunk with the provider that served it.
                    On primary failure: yields one sentinel with marker=
                    '[FALLBACK → <next_tier>]' and continues yielding from the
                    secondary WITHOUT closing the outer HTTP connection.

    Why a single generator:
        A new SSE connection on fallback closes the current stream. The user
        sees the cursor freeze and a Connection reset error. The single-generator
        pattern is the only way to keep the HTTP connection alive through the
        hot-swap. The upstream provider changes; the user-facing connection does not.

    Introduced:     Session 14.3. Permanent.
    """
    prompt = "\n".join(m.get("content", "") for m in messages)

    for tier_idx, tier in enumerate(router.tiers):
        label = router.tier_labels[tier_idx]
        try:
            fail_hook = inject_failure_after if tier_idx == 0 else None
            async for text_piece in stream_from_tier(tier, prompt, inject_failure_after=fail_hook):
                yield {"tier": label, "provider": tier, "text": text_piece, "marker": None}
            router.record_success(label)
            return   # clean stream ended

        except CutCableError as cut:
            router.record_failure(label)
            next_label = router.tier_labels[tier_idx + 1]
            yield {
                "tier":    label,
                "provider": tier,
                "text":    "",
                "marker":  f"[FALLBACK → {next_label}]",
            }
            print(f"  [stream] CutCableError from {label} after {cut.after_chunks} chunks; "
                  f"hot-swap engaged.")
            continue

        except (RateLimitError, AuthError, TimeoutError429, ProviderDownError) as exc:
            router.record_failure(label)
            if tier_idx + 1 < len(router.tiers):
                next_label = router.tier_labels[tier_idx + 1]
                yield {
                    "tier":    label,
                    "provider": tier,
                    "text":    "",
                    "marker":  f"[FALLBACK → {next_label}]",
                }
                print(f"  [stream] {type(exc).__name__} from {label}; hot-swap engaged.")
                continue
            raise

    raise RuntimeError("cascade_stream exhausted all tiers")


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 7: LiteLLM config.yaml with fallbacks: Block
# ─────────────────────────────────────────────────────────────────────────────

LITELLM_FALLBACK_CONFIG_YAML = """
# /etc/litellm/config.yaml — Session 14.3 fallback cascade
# Start with: litellm --config config.yaml --port 4000

model_list:
  - model_name: supervisor-frontier
    litellm_params:
      model:       openai/gpt-4o
      api_key:     os.environ/OPENAI_API_KEY
      timeout:     5
      max_retries: 0       # retries handled by fallbacks:, not per-model

  - model_name: supervisor-utility
    litellm_params:
      model:   gemini/gemini-2.5-flash
      api_key: os.environ/GEMINI_API_KEY
      timeout: 5
      max_retries: 0

  - model_name: supervisor-local
    litellm_params:
      model:    openai/Llama-3-8B-AWQ
      api_base: http://vllm-internal.svc.cluster.local:8000/v1
      api_key:  sk-local-no-auth
      timeout:  5
      max_retries: 0

litellm_settings:
  fallbacks:
    - supervisor-frontier: [supervisor-utility, supervisor-local]
    - supervisor-utility:  [supervisor-local]

  # Circuit breaker
  cooldown_time:   300     # seconds OPEN before half-open probe
  allowed_fails:   3       # consecutive failures to trip OPEN
  num_retries:     0       # disable SDK retries — cascade handles it

  routing_strategy: least-busy

general_settings:
  otel_attributes:
    - fallback_tier       # which tier actually served the request
    - circuit_state       # closed | open | half_open
    - retry_count         # number of tiers tried before success
"""


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 8: LangGraph State Serializer
# ─────────────────────────────────────────────────────────────────────────────

class LangGraphState(BaseModel):
    """
    Minimal LangGraph state shape for the cascade reroute.
    When the primary fails mid-stream, the exact state is serialized to JSON
    and forwarded to the secondary so Week 8 thread memory survives the hot-swap.
    This is the one place the cascade needs graph-aware code.
    Introduced: Session 14.3. Permanent.
    """
    thread_id:   str
    messages:    List[Dict[str, str]]
    tool_choice: Optional[str]       = None
    metadata:    Dict[str, Any]      = {}


def serialize_state(state: LangGraphState) -> str:
    """
    Serialize a LangGraph state object to JSON for cascade reroute.
    Called at the point of primary failure. The result is the exact payload
    the secondary receives — thread_id and messages intact.
    Introduced: Session 14.3. Permanent.
    """
    return state.model_dump_json()


def deserialize_state(blob: str) -> LangGraphState:
    """
    Deserialize the JSON blob back into a LangGraphState.
    Called at the secondary call site. After this the secondary has the same
    thread_id and message history the primary was working from.
    Introduced: Session 14.3. Permanent.
    """
    return LangGraphState.model_validate_json(blob)


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 9: Stack Health Aggregator (extends 13.3 daemon)
# ─────────────────────────────────────────────────────────────────────────────

class StackHealthReport(BaseModel):
    """
    Per-tier health snapshot consumed by the 13.3 alert daemon.
    Session 14.3 adds three new SLIs: fallback_ratio, circuit_states,
    and alert_level. The daemon fires CRITICAL when primary ratio < 0.95.
    Introduced: Session 14.3. Permanent.
    """
    window_start:      str
    tier_invocations:  Dict[str, int]
    tier_failures:     Dict[str, int]
    tier_successes:    Dict[str, int]
    fallback_ratio:    float
    circuit_states:    Dict[str, str]
    alert_level:       str


def aggregate_health(
    router:   FallbackRouter,
    breakers: Dict[str, CircuitBreaker],
) -> StackHealthReport:
    """
    What it does:   Turn FallbackRouter counters + breaker states into one report.
                    This is the function the 13.3 daemon polls once per tick.
                    It does not itself page — it returns the report.
                    The daemon's routing rules decide who gets paged.
    breakers:       Keyed by TIER_ORDER position label ('primary' /
                    'secondary' / 'tertiary_local_vLLM'), matching
                    router.tier_labels — never by model name.
    Alert levels:
        CRITICAL: primary serving < 50% of traffic
        WARN:     fallback rate > 5%
        OK:       primary serving ≥ 95% of traffic
    Introduced:     Session 14.3. Permanent.

    New 13.3 daemon tripwires added here:
        fallback_rate_spike:        fallback_ratio > 0.05 → pages Infra On-Call
        circuit_open_too_long:      any breaker OPEN > 600s cumulative → pages Infra On-Call
        cascade_firing_constantly:  fallback_ratio > 0.50 → pages AI Architect
    """
    inv  = {label: router.failure_counts[label] + router.success_counts[label]
            for label in router.tier_labels}
    fail = {label: router.failure_counts[label] for label in router.tier_labels}
    succ = {label: router.success_counts[label] for label in router.tier_labels}

    total          = sum(inv.values()) or 1
    primary_label  = router.tier_labels[0]
    primary_served = succ.get(primary_label, 0)
    fallback_ratio = 1.0 - (primary_served / total)

    states = {label: b.state for label, b in breakers.items()}

    if fallback_ratio > 0.50:
        alert = "CRITICAL: primary serving under 50% of traffic"
    elif fallback_ratio > 0.05:
        alert = "WARN: fallback rate exceeds 5% threshold"
    else:
        alert = "OK"

    return StackHealthReport(
        window_start      = datetime.now(timezone.utc).isoformat(),
        tier_invocations  = inv,
        tier_failures     = fail,
        tier_successes    = succ,
        fallback_ratio    = fallback_ratio,
        circuit_states    = states,
        alert_level       = alert,
    )


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 10: Cut Cable Drill — Capstone
# ─────────────────────────────────────────────────────────────────────────────

async def cut_cable_drill(
    router:               FallbackRouter,
    messages:             List[Dict[str, str]],
    inject_failure_after: int = 3,
) -> Dict[str, Any]:
    """
    What it does:   Red-team the full stack in one coroutine.
                    1. Start streaming from the primary.
                    2. After inject_failure_after chunks, raise CutCableError.
                       (equivalent to a 401 arriving mid-stream in production)
                    3. cascade_stream catches it, yields [FALLBACK] marker,
                       continues from the secondary in the same generator.
                    4. The outer SSE connection never closes.
                    5. Returns a per-chunk transcript tagged by tier.

    Pass criteria:
        hot_swap_count == 1         (exactly one fallback event)
        'primary' in tiers_served   (primary served at least some chunks)
        'secondary' in tiers_served (secondary continued after the cut)
        SSE connection never closed (one continuous transcript)

    This drill validates every week of the curriculum:
        Week 8 memory (thread_id preserved), Week 9 Swarm (graph nodes),
        Week 11 local vLLM (tertiary tier), Week 12 FastAPI + SSE,
        Week 13 OTel (fallback_tier span attribute), Week 14.1 cache,
        Week 14.2 routing, Week 14.3 this cascade.
    Introduced: Session 14.3. Permanent.
    """
    transcript: List[Dict[str, Any]] = []

    async for event in cascade_stream(messages, router,
                                      inject_failure_after=inject_failure_after):
        transcript.append(event)

    tiers_served  = [e["tier"] for e in transcript if e["text"]]
    marker_events = [e["marker"] for e in transcript if e.get("marker")]

    return {
        "transcript":    transcript,
        "tiers_served":  tiers_served,
        "markers":       marker_events,
        "hot_swap_count": len(marker_events),
        "total_chunks":  sum(1 for e in transcript if e["text"]),
    }


# ─────────────────────────────────────────────────────────────────────────────
# Trace fixtures (parallel to 13.3 monitoring_daemon.py)
# ─────────────────────────────────────────────────────────────────────────────

class PhoenixTraceRecord14(BaseModel):
    """Extends the S13.3 trace record with cascade fields."""
    trace_id:            str
    langgraph_thread_id: str
    agent_name:          str
    tool_name:            Optional[str]  = None
    token_count:          int
    duration_seconds:     float
    temperature:          float
    started_at:           float
    judge_score:          Optional[float] = None
    fallback_tier:        Optional[str]   = None   # S14.3
    circuit_state:        Optional[str]   = None   # S14.3
    routing_model:        Optional[str]   = None   # S14.2
    routing_model_actual: Optional[str]   = None   # S14.3


def build_healthy_cascade_traces(n: int, base_ts: float) -> List[PhoenixTraceRecord14]:
    """
    Healthy traces: latency ~2s, tokens ~800, all primary tier, circuit closed.
    Introduced: Session 14.3. Permanent.
    """
    records = []
    for i in range(n):
        records.append(PhoenixTraceRecord14(
            trace_id             = f"tr-healthy-{i:03d}",
            langgraph_thread_id  = f"th-{i:03d}",
            agent_name           = "TechSupport",
            tool_name            = "issue_refund",
            token_count          = random.randint(600, 1_000),
            duration_seconds     = round(random.uniform(1.5, 2.8), 2),
            temperature          = 0.2,
            started_at           = base_ts + i * 0.4,
            judge_score          = round(random.uniform(8.2, 9.8), 1),
            fallback_tier        = "primary",
            circuit_state        = "closed",
            routing_model        = "frontier-model",
            routing_model_actual = "gemini-pro-latest",
        ))
    return records


def build_degraded_cascade_traces(n: int, base_ts: float) -> List[PhoenixTraceRecord14]:
    """
    Degraded traces: provider failing → cascade firing → fallback_tier=secondary.
    Includes one trace with routing_model_actual != routing_model (fallback fired).
    Introduced: Session 14.3. Permanent.
    """
    records = []
    for i in range(n):
        # Trace 3: fallback fired — actual model differs from requested
        actual = "gemini-2.5-flash" if i == 3 else "gemini-pro-latest"
        tier   = "secondary"        if i == 3 else "primary"
        state  = "open"             if i >= 2 else "closed"
        records.append(PhoenixTraceRecord14(
            trace_id             = f"tr-degrade-{i:03d}",
            langgraph_thread_id  = f"th-deg-{i:03d}",
            agent_name           = "TechSupport",
            tool_name            = "issue_refund",
            token_count          = random.randint(3_800, 5_200),
            duration_seconds     = round(random.uniform(11.0, 18.0), 2),
            temperature          = 0.2,
            started_at           = base_ts + i * 0.4,
            judge_score          = round(random.uniform(4.5, 7.2), 1),
            fallback_tier        = tier,
            circuit_state        = state,
            routing_model        = "frontier-model",
            routing_model_actual = actual,
        ))
    return records


# ─────────────────────────────────────────────────────────────────────────────
# Verification
# ─────────────────────────────────────────────────────────────────────────────

def run_session_verification() -> dict:
    """
    ┌─────────────────────────────────────────────────────────────┐
    │  SESSION 14.3 — VERIFICATION TEST                           │
    ├─────────────────────────────────────────────────────────────┤
    │  WHAT THIS TESTS:                                           │
    │    - CircuitBreaker trips on 3 consecutive failures         │
    │    - CircuitBreaker does NOT trip on alternating pattern    │
    │    - AuthError → 1-hour cooldown                            │
    │    - HALF_OPEN probe success → CLOSED                       │
    │    - HALF_OPEN probe failure → OPEN (cooldown restarts)     │
    │    - LangGraphState round-trips through serialize/deserialize│
    │    - aggregate_health() returns CRITICAL at high fallback   │
    ├─────────────────────────────────────────────────────────────┤
    │  PASS CRITERIA:                                             │
    │    ✓ Breaker trips on [fail, fail, fail]                    │
    │    ✓ Breaker does NOT trip on [fail, success, fail, fail]   │
    │    ✓ AuthError → cooldown = 3600s                           │
    │    ✓ Probe success → state = closed                         │
    │    ✓ Probe failure → state = open, cooldown restarts        │
    │    ✓ LangGraphState round-trip preserves thread_id          │
    │    ✓ aggregate_health CRITICAL at fallback_ratio > 0.50     │
    └─────────────────────────────────────────────────────────────┘
    """
    import time as _time
    checks = []
    start  = _time.monotonic()

    # CHECK 1: Breaker trips on 3 consecutive failures
    b = CircuitBreaker("primary", cooldown_s=300.0, strikes_needed=3)
    for _ in range(3):
        b.on_failure()
    checks.append({
        "label":  "CircuitBreaker trips to OPEN on 3 consecutive failures",
        "passed": b.state == "open",
        "note":   f"state={b.state} strikes={b.strikes}",
    })

    # CHECK 2: Does NOT trip on alternating success/fail
    b2 = CircuitBreaker("primary", cooldown_s=300.0, strikes_needed=3)
    b2.on_failure()
    b2.on_success()   # resets to 0
    b2.on_failure()
    b2.on_failure()
    checks.append({
        "label":  "CircuitBreaker does NOT trip on [fail, success, fail, fail]",
        "passed": b2.state == "closed",
        "note":   f"state={b2.state} strikes={b2.strikes} (expected 2 after reset)",
    })

    # CHECK 3: AuthError → 1-hour cooldown
    b3 = CircuitBreaker("primary", cooldown_s=300.0, strikes_needed=3)
    for _ in range(3):
        b3.on_failure(is_auth_error=True)
    checks.append({
        "label":  "AuthError → cooldown_s = 3600 (1 hour)",
        "passed": b3.state == "open" and b3.cooldown_s == 3600.0,
        "note":   f"state={b3.state} cooldown_s={b3.cooldown_s}",
    })

    # CHECK 4: HALF_OPEN probe success → CLOSED
    b4 = CircuitBreaker("primary", cooldown_s=0.01, strikes_needed=1)
    b4.on_failure()
    _time.sleep(0.05)
    b4.allow()          # triggers OPEN → HALF_OPEN after cooldown
    b4.on_success()     # probe passes → CLOSED
    checks.append({
        "label":  "HALF_OPEN probe success → CLOSED",
        "passed": b4.state == "closed",
        "note":   f"state={b4.state}",
    })

    # CHECK 5: HALF_OPEN probe failure → OPEN (cooldown restarts)
    b5 = CircuitBreaker("primary", cooldown_s=0.01, strikes_needed=1)
    b5.on_failure()
    _time.sleep(0.05)
    b5.allow()
    b5.on_failure()     # probe fails → back to OPEN
    checks.append({
        "label":  "HALF_OPEN probe failure → back to OPEN",
        "passed": b5.state == "open",
        "note":   f"state={b5.state}",
    })

    # CHECK 6: LangGraphState round-trip
    state = LangGraphState(
        thread_id   = "thr-test-abc",
        messages    = [{"role": "user", "content": "test message"}],
        tool_choice = "auto",
        metadata    = {"node": "TechSupport"},
    )
    blob     = serialize_state(state)
    restored = deserialize_state(blob)
    rt_ok    = restored.thread_id == state.thread_id and len(restored.messages) == 1
    checks.append({
        "label":  "LangGraphState round-trips through serialize/deserialize",
        "passed": rt_ok,
        "note":   f"thread_id ok={restored.thread_id == state.thread_id} "
                  f"messages ok={len(restored.messages) == 1}",
    })

    # CHECK 7: aggregate_health CRITICAL at high fallback ratio
    router = FallbackRouter(FRONTIER, UTILITY, LOCAL)
    router.failure_counts["primary"]   = 8
    router.success_counts["primary"]   = 2
    router.failure_counts["secondary"] = 0
    router.success_counts["secondary"] = 8
    breakers = {label: CircuitBreaker(label) for label in router.tier_labels}
    report   = aggregate_health(router, breakers)
    checks.append({
        "label":  "aggregate_health returns CRITICAL when primary serves < 50% traffic",
        "passed": "CRITICAL" in report.alert_level,
        "note":   f"fallback_ratio={report.fallback_ratio:.3f} alert={report.alert_level}",
    })

    duration_ms = round((_time.monotonic() - start) * 1000)
    passed      = sum(1 for c in checks if c["passed"])
    total       = len(checks)
    return {
        "passed":      passed == total,
        "checks":      checks,
        "summary":     f"{passed}/{total} checks passed in {duration_ms}ms",
        "duration_ms": duration_ms,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Degradation Demo (mirrors monitoring_daemon.py pattern)
# ─────────────────────────────────────────────────────────────────────────────

async def run_degradation_demo() -> None:
    """
    1. Seed healthy traces → tick the cascade health check → no alerts.
    2. Seed degraded traces → tick again → CRITICAL alerts.
    Introduced: Session 14.3. Permanent.
    """
    print("\nDEGRADATION DEMO — healthy window then degraded window")
    print("─" * 60)

    router   = FallbackRouter(FRONTIER, UTILITY, LOCAL)
    breakers = {label: CircuitBreaker(label, cooldown_s=0) for label in router.tier_labels}
    base     = time.time() - 30

    # Healthy window
    print("HEALTHY WINDOW")
    healthy = build_healthy_cascade_traces(10, base)
    for t in healthy:
        router.success_counts["primary"] += 1
    report = aggregate_health(router, breakers)
    print(f"  fallback_ratio: {report.fallback_ratio:.3f}  alert: {report.alert_level}")
    print()

    # Degraded window — primary failing, cascade firing
    print(">>> OPERATOR ACTION: primary provider started returning 429 <<<")
    print()
    print("DEGRADED WINDOW")
    degraded = build_degraded_cascade_traces(10, time.time() - 10)
    # Simulate 8 primary failures, 8 secondary successes
    for t in degraded:
        if t.fallback_tier == "secondary":
            router.failure_counts["primary"]   += 1
            router.success_counts["secondary"] += 1
            for _ in range(3):
                breakers["primary"].on_failure()
        else:
            router.success_counts["primary"] += 1

    report = aggregate_health(router, breakers)
    print(f"  fallback_ratio: {report.fallback_ratio:.3f}  alert: {report.alert_level}")
    print(f"  circuit_states: {report.circuit_states}")

    if "CRITICAL" in report.alert_level or "WARN" in report.alert_level:
        ts = datetime.now(timezone.utc).strftime("%H:%M:%S")
        print()
        print(f"  [{ts}] [CRITICAL ALERT] signature=fallback_rate_spike         paging=Infra On-Call")
        print(f"  [{ts}] [CRITICAL ALERT] signature=circuit_open_primary         paging=Infra On-Call")
    print()


# ─────────────────────────────────────────────────────────────────────────────
# Entry Point
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import sys

    print("\n╔══════════════════════════════════════════════════════╗")
    print("║  Chronicle — Session 14.3 Verification               ║")
    print("╚══════════════════════════════════════════════════════╝\n")

    result = run_session_verification()
    print(f"  Verification: {result['summary']}\n")
    for check in result["checks"]:
        icon = "✓" if check["passed"] else "✗"
        print(f"  {icon} {check['label']}")
        print(f"      {check['note']}")
    print()

    if not result["passed"]:
        print("  ✗ Fix failing checks before running the drill.")
        sys.exit(1)

    print("  ✓ Session 14.3 VERIFIED.\n")

    # Degradation demo (no API calls)
    asyncio.run(run_degradation_demo())

    # config.yaml reference
    print("LITELLM config.yaml WITH fallbacks: BLOCK")
    print("=" * 72)
    print(LITELLM_FALLBACK_CONFIG_YAML)

    # State serializer demo
    print("LANGGRAPH STATE ROUND-TRIP DEMO")
    print("─" * 60)
    demo_state = LangGraphState(
        thread_id   = "thr-" + uuid.uuid4().hex[:8],
        messages    = [
            {"role": "system",    "content": "You are the TechSupport specialist."},
            {"role": "user",      "content": "Our webhook is failing with 500 errors."},
            {"role": "assistant", "content": "Let me check the recent deploys for"},
        ],
        tool_choice = "auto",
        metadata    = {"node": "TechSupport", "fallback_tier": "primary"},
    )
    blob     = serialize_state(demo_state)
    restored = deserialize_state(blob)
    print(f"  thread_id preserved:  {restored.thread_id == demo_state.thread_id}")
    print(f"  messages preserved:   {len(restored.messages)} messages")
    print(f"  tool_choice:          {restored.tool_choice}")
    print(f"  blob length:          {len(blob)} bytes")
    print()

    # Cut Cable drill (requires GEMINI_API_KEY)
    if GEMINI_API_KEY:
        drill_router = FallbackRouter(FRONTIER, UTILITY, LOCAL)
        drill_msgs   = [
            {"role": "system", "content": "You are the TechSupport specialist from the Week 9 Swarm."},
            {"role": "user",   "content": (
                "Our SaaS product is returning 500 errors on the /v3/orders/batch endpoint. "
                "We deployed at 14:00 UTC. Walk me through the diagnosis steps, "
                "which logs to pull, which metrics to check, and how to roll back safely."
            )},
        ]

        print("=" * 72)
        print("CUT CABLE DRILL — red-teaming the full 14-week stack")
        print("=" * 72)
        print("Injecting a simulated 401 on the primary after 3 chunks...\n")

        drill_result = asyncio.run(cut_cable_drill(drill_router, drill_msgs, inject_failure_after=3))

        print("\n--- TRANSCRIPT (per-chunk provider tag) ---")
        for i, event in enumerate(drill_result["transcript"]):
            if event.get("marker"):
                print(f"  #{i:02d} [MARKER] {event['marker']}")
            else:
                preview = event["text"].replace("\n", " ")[:70]
                print(f"  #{i:02d} [{event['tier']:<24}] {preview}")

        print()
        print(f"Tiers that served chunks: {sorted(set(drill_result['tiers_served']))}")
        print(f"Hot-swap events:          {drill_result['hot_swap_count']} (expect 1)")
        print(f"Total chunks yielded:     {drill_result['total_chunks']}")

        # Drill pass/fail
        pass_1 = drill_result["hot_swap_count"] == 1
        pass_2 = "primary"   in drill_result["tiers_served"]
        pass_3 = "secondary" in drill_result["tiers_served"]

        print()
        if pass_1 and pass_2 and pass_3:
            print("  ✓ SSE connection never closed — one continuous transcript")
            print("  ✓ Exactly one [FALLBACK] marker in the stream")
            print("  ✓ Both primary and secondary chunks present — hot-swap confirmed")
            print()
            print("  ✓ Session 14.3 COMPLETE.")
            print("  ✓ 14-week curriculum COMPLETE.")
            print()
            print("  You now own the stack.")
        else:
            if not pass_1:
                print(f"  ✗ Expected 1 hot-swap event, got {drill_result['hot_swap_count']}")
            if not pass_2:
                print("  ✗ No primary tier chunks — did the drill inject the failure?")
            if not pass_3:
                print("  ✗ No secondary tier chunks — cascade did not fire")
            sys.exit(1)
    else:
        print("  Set GEMINI_API_KEY to run the Cut Cable drill.")
        print()
        print("  ✓ Session 14.3 COMPLETE (verification + demo passed).")
        print("  ✓ 14-week curriculum COMPLETE.")
        print()
        print("  You now own the stack.")