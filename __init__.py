"""laya-router: rewrite each provider request's model with a local Laya fine-tune decision.

Cache economics: provider prompt caches are keyed per model, so a mid-session
switch makes the next request re-read the whole context at full input price.
Decisions happen once per turn; the session stays sticky on one model and a
switch must clear the cost gate in `_gate_switch` (small context, compaction
reset, allowance-normalized cheap re-read, or a repeated confident pick).
A vetoed expensive pick is substituted with the highest-probability runner-up
whose re-read is allowance-cheap at the current context.

Observers: post_api_request / post_auxiliary_call meter what each request
actually cost (OpenCode allowance + cache token counters) into
~/.hermes/laya-allowance.json, and every routed decision is appended to
~/.hermes/laya-decisions.jsonl — the evidence base for a future retrain.
"""

from __future__ import annotations

import json
import os
import sys
import threading
import time
import urllib.error
import urllib.request

__all__ = ["register"]


def _say(msg: str, enabled: bool) -> None:
    """Single log channel: stderr, where the systemd journal picks it up."""
    if not enabled:
        return
    try:
        print("[laya-router] " + msg, file=sys.stderr, flush=True)
    except Exception:
        pass

_PLUGIN_DIR = os.path.dirname(os.path.abspath(__file__))
_DEFAULT_QUESTIONS = os.path.join(_PLUGIN_DIR, "questions.json")
_DEFAULT_COSTS = os.path.join(_PLUGIN_DIR, "model-costs.json")

# Metering / decision-log defaults live at the HERMES_HOME level so plugin
# re-copies never wipe them.
_HERMES_HOME = os.path.join(os.path.expanduser("~"), ".hermes")
_DEFAULT_METER_FILE = os.path.join(_HERMES_HOME, "laya-allowance.json")
_DEFAULT_DECISIONS_FILE = os.path.join(_HERMES_HOME, "laya-decisions.jsonl")
_OPENCODE_SESSION_HEADER = "x-opencode-session"
_DECISION_STATE_CHARS = 600

# (session_id, model) usage meters, written after every provider response.
_meter: dict[str, dict] = {}
_meter_lock = threading.Lock()
_meter_warned = False
_meter_debug_done = False
_decisions_lock = threading.Lock()

# turn_id -> model at the first middleware call of that turn (the session primary).
# turn_id -> model settled for that turn (router pick, or the kept session route).
_MAX_TRACKED_TURNS = 512
_turn_primary: dict[str, str] = {}
_turn_route: dict[str, str] = {}
_turn_lock = threading.Lock()

# session_id -> sticky route / last raw (pre-gate) pick / last seen context tokens.
_MAX_TRACKED_SESSIONS = 256
_session_route: dict[str, str] = {}
_session_raw: dict[str, str] = {}
_session_ctx: dict[str, int] = {}
_session_lock = threading.Lock()

# A context that shrank this much since the last turn start reads as a
# compaction: the cache is cold anyway, so a switch is free.
_COMPACTION_RATIO = 0.6

_questions_cache: dict[str, dict] = {}
_questions_lock = threading.Lock()

_costs_cache: dict[str, dict] = {}
_costs_lock = threading.Lock()


def _get(ctx, key, default):
    try:
        return ctx.get_config(key, default=default)
    except Exception:
        return default


def _load_questions(path: str) -> dict:
    key = path or _DEFAULT_QUESTIONS
    with _questions_lock:
        cached = _questions_cache.get(key)
        if cached is not None:
            return cached
    with open(key, encoding="utf-8") as f:
        data = json.load(f)
    if "target_model" not in data or "criteria" not in data["target_model"]:
        raise ValueError("questions file missing target_model.criteria")
    with _questions_lock:
        _questions_cache[key] = data
    return data


def _load_costs(path: str):
    """Per-model {input, cache_read, cap, training}; None when the table itself is unusable.

    The two failure tiers degrade differently: a table that loaded but lacks
    an entry makes the gate keep sticky (that model cannot be priced), while a
    missing/unreadable table lets switches through — refusing to route at all
    because prices are unknown would silently disable the router.
    """
    key = path or _DEFAULT_COSTS
    with _costs_lock:
        if key in _costs_cache:
            return _costs_cache[key]
    try:
        with open(key, encoding="utf-8") as f:
            data = json.load(f)
        models = data.get("models") if isinstance(data, dict) else None
        models = models if isinstance(models, dict) else {}
    except Exception:
        with _costs_lock:
            _costs_cache[key] = None
        return None
    with _costs_lock:
        _costs_cache[key] = models
    return models


def _content_text(content) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, dict):
                if item.get("type") == "text":
                    parts.append(str(item.get("text") or ""))
            elif isinstance(item, str):
                parts.append(item)
        return "\n".join(p for p in parts if p)
    return str(content)


def _estimate_tokens(messages) -> int:
    """Whole-conversation size in ~tokens (chars/4). The gate prices the re-read of all of it."""
    if not isinstance(messages, list):
        return 0
    chars = 0
    for msg in messages:
        if isinstance(msg, dict):
            chars += len(_content_text(msg.get("content")))
    return chars // 4


def _project_state(messages, max_chars: int) -> str:
    """Recent user + tool text as a flat prompt for the classifier.

    The fine-tune was trained on user prompts; tool-loop follow-ups append the
    latest tool outcomes so the decision sees what the model is actually about
    to process, not only the original ask.
    """
    if not isinstance(messages, list):
        return ""
    parts: list[str] = []
    window = messages[-16:]
    for msg in window:
        if not isinstance(msg, dict):
            continue
        role = msg.get("role") or ""
        text = _content_text(msg.get("content")).strip()
        if role == "user" and text:
            parts.append(text)
        elif role == "tool":
            label = str(msg.get("name") or msg.get("tool_call_id") or "tool")
            if text:
                parts.append("[tool %s] %s" % (label, text[:1500]))
            else:
                parts.append("[tool %s] (empty)" % label)
        elif role == "assistant" and not text:
            # tool-call-only turns: surface which tools ran
            calls = msg.get("tool_calls") or []
            names = []
            for c in calls:
                if isinstance(c, dict):
                    fn = c.get("function") or {}
                    name = fn.get("name")
                    if name:
                        names.append(str(name))
            if names:
                parts.append("[called] " + ", ".join(names))
    state = "\n".join(parts).strip()
    if len(state) > max_chars:
        state = state[:max_chars]
    return state


def _post_laya(base_url: str, model: str, state: str, questions: dict, timeout_s: float) -> dict:
    url = base_url.rstrip("/") + "/v1/systemone"
    payload = json.dumps(
        {
            "model": model,
            "state": state,
            "questions": {"target_model": questions["target_model"]},
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=payload,
        headers={"Content-Type": "application/json", "Accept": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        body = resp.read()
    return json.loads(body.decode("utf-8"))


def _extract_choice(body: dict) -> tuple[str | None, float]:
    ans = ((body.get("answers") or {}).get("target_model")) or {}
    choice = ans.get("choice")
    if not choice:
        return None, 0.0
    conf = ans.get("answer_confidence")
    if conf is None:
        conf = ans.get("confidence")
    try:
        conf_f = float(conf)
    except (TypeError, ValueError):
        conf_f = 1.0
    return str(choice), conf_f


def _bounded_set(store: dict, key: str, value, lock: threading.Lock, cap: int) -> None:
    """Set with the same bounded-eviction contract as `_remember_turn`."""
    with lock:
        if key in store:
            store[key] = value
            return
        if len(store) >= cap:
            for old in list(store.keys())[: cap // 4]:
                store.pop(old, None)
        store[key] = value


def _remember_turn(turn_id: str, model: str) -> None:
    _bounded_set(_turn_primary, turn_id, model, _turn_lock, _MAX_TRACKED_TURNS)


def _seeded_primary(turn_id: str) -> str | None:
    with _turn_lock:
        return _turn_primary.get(turn_id)


def _turn_route_get(turn_id: str) -> str | None:
    with _turn_lock:
        return _turn_route.get(turn_id)


def _turn_route_set(turn_id: str, model: str) -> None:
    _bounded_set(_turn_route, turn_id, model, _turn_lock, _MAX_TRACKED_TURNS)


def _session_get(store: dict, session_id: str):
    with _session_lock:
        return store.get(session_id)


def _extract_usage(usage) -> dict:
    """Best-effort metering fields from a Hermes-normalized usage dict (fail-open).

    Preference order, matching what each layer reports:
    1. Hermes-normalized counters (`input_tokens` excludes cache reads,
       `prompt_tokens` is the whole prompt) — observed live on 2026-12-07.
    2. The OpenCode `opencode` envelope (allowance + billed token counters).
    3. Flat OpenAI-style fields. Everything is optional; the meter records
       what exists.
    """
    out = {"allowance": None, "cost": None, "input": None, "output": None,
           "cache_read": None, "cache_write": None, "reasoning": None}
    if not isinstance(usage, dict):
        return out
    try:
        if usage.get("input_tokens") is not None:
            out["input"] = int(usage["input_tokens"])
        if usage.get("output_tokens") is not None:
            out["output"] = int(usage["output_tokens"])
        if usage.get("cache_read_tokens") is not None:
            out["cache_read"] = int(usage["cache_read_tokens"])
        if usage.get("cache_write_tokens") is not None:
            out["cache_write"] = int(usage["cache_write_tokens"])
        if usage.get("reasoning_tokens") is not None:
            out["reasoning"] = int(usage["reasoning_tokens"])
    except (TypeError, ValueError):
        pass
    oc = usage.get("opencode")
    if isinstance(oc, dict):
        try:
            if oc.get("allowance") is not None:
                out["allowance"] = float(oc["allowance"])
        except (TypeError, ValueError):
            pass
        toks = oc.get("tokens")
        if isinstance(toks, dict):
            for src, dst in (("input", "input"), ("output", "output"), ("cache_read", "cache_read")):
                try:
                    if out[dst] is None and toks.get(src) is not None:
                        out[dst] = int(toks[src])
                except (TypeError, ValueError):
                    pass
            try:
                if out["cache_write"] is None:
                    out["cache_write"] = int((toks.get("cache_write_5m") or 0) + (toks.get("cache_write_1h") or 0))
            except (TypeError, ValueError):
                pass
    try:
        if usage.get("cost") is not None:
            out["cost"] = float(usage["cost"])
    except (TypeError, ValueError):
        pass
    for src, dst in (("prompt_tokens", "input"), ("completion_tokens", "output")):
        try:
            if out[dst] is None and usage.get(src) is not None:
                out[dst] = int(usage[src])
        except (TypeError, ValueError):
            pass
    return out


def _meter_add(session_id: str, model: str, fields: dict, estimated: bool = False) -> dict:
    """Accumulate one response's metering fields; returns the running entry."""
    key = "%s::%s" % (session_id, model)
    with _meter_lock:
        entry = _meter.setdefault(key, {
            "requests": 0, "allowance": 0.0, "cost": 0.0,
            "input": 0, "output": 0, "cache_read": 0, "cache_write": 0,
            "reasoning": 0, "allowance_seen": False, "cost_seen": False,
            "estimated": False,
        })
        entry["requests"] += 1
        for k in ("input", "output", "cache_read", "cache_write", "reasoning"):
            if fields.get(k) is not None:
                entry[k] += int(fields[k])
        if fields.get("allowance") is not None:
            entry["allowance"] += float(fields["allowance"])
            entry["allowance_seen"] = True
        if fields.get("cost") is not None:
            entry["cost"] += float(fields["cost"])
            entry["cost_seen"] = True
        if estimated:
            entry["estimated"] = True
        return entry


def _meter_save(path: str) -> None:
    """Persist the meter atomically; one warning when the path is unusable."""
    global _meter_warned
    try:
        tmp = path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            rows = {}
            with _meter_lock:
                for key, entry in _meter.items():
                    session, _, model = key.partition("::")
                    rows.setdefault(session, {})[model] = dict(entry)
            json.dump({"sessions": rows}, f, indent=1, sort_keys=True)
        os.replace(tmp, path)
    except Exception:
        if not _meter_warned:
            _meter_warned = True
            _say("meter file not writable (%s); metering stays in memory" % path, True)


def _log_decision(path: str, entry: dict) -> None:
    """Append one routed decision for the future-retrain evidence base."""
    try:
        with _decisions_lock:
            with open(path, "a", encoding="utf-8") as f:
                f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    except Exception:
        pass


def _pick_substitute(
    probs: dict,
    vetoed: str,
    ctx_tokens: int,
    last_ctx,
    last_raw,
    costs: dict,
    free_tokens: int,
    max_cost_usd: float,
    max_burn: float,
):
    """Highest-probability runner-up whose re-read is allowance-cheap here.

    Only the always-cheap rules qualify a runner-up (small ctx, compaction,
    cheap re-read): the persistent-confident rule belongs to the model the
    router actually repeats, not to a substitute. Returns the model or None.
    """
    if not isinstance(probs, dict) or not probs:
        return None
    ranked = sorted(
        ((str(m), p) for m, p in probs.items() if isinstance(p, (int, float))),
        key=lambda kv: float(kv[1]),
        reverse=True,
    )
    for cand, _prob in ranked:
        if cand == vetoed or cand not in costs:
            continue
        allowed, reason = _gate_switch(
            cand, 0.0, ctx_tokens, last_ctx, last_raw, costs,
            free_tokens, max_cost_usd, max_burn, 0.0,
        )
        if allowed and reason.startswith(("small ctx", "compaction", "cheap re-read")):
            return cand
    return None


def _rewrite_session_header(request: dict, target: str) -> bool:
    """Append `::<target>` to the request's OpenCode session header, if present.

    The header rides on `request["extra_headers"]` (Hermes merges it before
    middleware, and per-request values win). A per-(conversation, model) key
    keeps each model's relay affinity separate, so returning to a model may
    find its prefix cache warm. Never fabricated when absent.
    """
    headers = request.get("extra_headers")
    if not isinstance(headers, dict):
        return False
    for key in list(headers.keys()):
        if str(key).lower() != _OPENCODE_SESSION_HEADER:
            continue
        value = str(headers.get(key) or "")
        if not value or value.endswith("::" + target):
            return False
        headers[key] = "%s::%s" % (value, target)
        return True
    return False


def _gate_switch(
    choice: str,
    conf: float,
    ctx_tokens: int,
    last_ctx,
    last_raw,
    costs: dict,
    free_tokens: int,
    max_cost_usd: float,
    max_burn: float,
    conf_gate: float,
) -> tuple[bool, str]:
    """Is abandoning the session's warm cache for `choice` worth it? Ordered rules.

    1. small context: the re-read is pennies even at catalog-worst prices;
       works without a cost table.
    2. compaction: the context just shrank, so the cache is cold anyway.
    3. cheap re-read: allowance-normalized burn (re-read tokens x input price
       / monthly cap) at or under `switch_max_burn` — dollars under-price
       low-cap premium models ($0.086 into a $15-cap flagship is 0.57% of its
       month), so burn is the primary test; `switch_max_cost_usd` stays a
       secondary dollar ceiling, and cap-less cost entries fall back to it.
    4. expensive: only when the router repeated the same pick on the previous
       turn too AND confidence is at or above the gate. One-off expensive
       picks at large contexts are usually noise; repeated ones are not.
    Unknown cost (model missing from the table) fails toward keeping sticky.
    """
    if ctx_tokens < free_tokens:
        return True, "small ctx (~%dk tok)" % (ctx_tokens // 1000)
    if isinstance(last_ctx, int) and last_ctx > 0 and ctx_tokens < int(last_ctx * _COMPACTION_RATIO):
        return True, "compaction (~%dk -> ~%dk tok)" % (last_ctx // 1000, ctx_tokens // 1000)
    info = costs.get(choice)
    cost = None
    burn = None
    if isinstance(info, dict):
        try:
            cost = ctx_tokens / 1_000_000.0 * float(info["input"])
        except (TypeError, ValueError, KeyError):
            cost = None
        cap = info.get("cap")
        if cost is not None and cap:
            try:
                burn = cost / float(cap)
            except (TypeError, ValueError, ZeroDivisionError):
                burn = None
    if cost is None:
        return False, "cost unknown for %s (refresh model-costs.json?)" % choice
    if cost <= max_cost_usd and (burn is None or burn <= max_burn):
        if burn is not None:
            return True, "cheap re-read (burn %.4f, $%.3f)" % (burn, cost)
        return True, "cheap re-read ($%.3f)" % cost
    if last_raw == choice and conf >= conf_gate:
        extra = "burn %.4f, " % burn if burn is not None else ""
        return True, "persistent pick conf=%.3f (%sre-read $%.3f)" % (conf, extra, cost)
    if burn is not None and burn > max_burn:
        return False, "switch burn %.4f > %.4f (re-read $%.3f)" % (burn, max_burn, cost)
    return False, "switch $%.3f > $%.2f" % (cost, max_cost_usd)


def on_llm_request(**kwargs):
    """Decide the model for this provider call via Laya; hands off during Hermes fallback."""
    request = dict(kwargs.get("request") or {})
    ctx = kwargs.get("_laya_ctx")
    if ctx is None:
        # register() binds ctx via closure; this path is only for direct tests
        return None

    session_id = str(kwargs.get("session_id") or "")
    turn_id = str(kwargs.get("turn_id") or "") or ("s:" + session_id)
    context_model = str(kwargs.get("model") or request.get("model") or "")
    log_enabled = bool(_get(ctx, "log", True))
    sticky = bool(_get(ctx, "sticky", True))
    per_model_header = bool(_get(ctx, "session_id_per_model", False))

    # Seed the turn's primary (session route before any of our rewrites / fallback swaps).
    # No seeded primary yet == this is the turn's first provider call.
    primary = _seeded_primary(turn_id)
    turn_start = primary is None
    if turn_start:
        _remember_turn(turn_id, context_model or "unknown")
        primary = context_model or "unknown"

    if not context_model:
        _say("skip: no context model (turn=%s)" % turn_id, log_enabled)
        return None

    route = _turn_route_get(turn_id)

    if sticky and not turn_start:
        # Follow-up within the turn: no decision call; keep the turn on one model.
        if route:
            if context_model == route:
                return None
            if context_model == primary:
                # Hermes reverted to its configured default between calls: re-apply.
                request["model"] = route
                if per_model_header:
                    _rewrite_session_header(request, route)
                _say("turn route: %s -> %s (turn=%s)" % (context_model, route, turn_id), log_enabled)
                return {
                    "request": request,
                    "source": "laya-router",
                    "reason": "turn route %s" % route,
                }
            # A model neither we nor the session configured: Hermes fallback in effect.
            _say(
                "hands off: fallback active (%s -> %s, turn=%s)" % (primary, context_model, turn_id),
                log_enabled,
            )
            return None
        # Turn state lost (plugin reload mid-turn): fall through and re-decide.

    if not sticky:
        # Legacy per-call routing: keep the pre-sticky contract verbatim.
        if context_model != primary:
            _say(
                "hands off: fallback active (%s -> %s, turn=%s)" % (primary, context_model, turn_id),
                log_enabled,
            )
            return None

    laya_url = _get(ctx, "laya_url", "http://127.0.0.1:8000")
    laya_model = _get(ctx, "laya_model", "router")
    questions_path = _get(ctx, "questions_file", "") or ""
    costs_path = _get(ctx, "costs_file", "") or ""
    state_max = int(_get(ctx, "state_max_chars", 4000) or 4000)
    timeout_s = float(_get(ctx, "timeout_s", 5.0) or 5.0)
    gate = float(_get(ctx, "confidence_gate", 0.0) or 0.0)
    free_tokens = int(_get(ctx, "switch_free_tokens", 8000) or 8000)
    max_cost_usd = float(_get(ctx, "switch_max_cost_usd", 0.50) or 0.50)
    max_burn = float(_get(ctx, "switch_max_burn", 0.002) or 0.002)
    conf_gate = float(_get(ctx, "expensive_conf_gate", 0.85) or 0.85)
    dry_run = bool(_get(ctx, "dry_run", False))
    substitute = bool(_get(ctx, "substitute_expensive", True))
    decisions_on = bool(_get(ctx, "decision_log", True))
    decisions_path = str(_get(ctx, "decision_log_file", "") or "") or _DEFAULT_DECISIONS_FILE

    try:
        questions = _load_questions(questions_path)
    except Exception as exc:
        # Bad questions file: never break the turn.
        _say("questions file unusable (%s); leaving request unchanged" % exc, log_enabled)
        return None

    criteria = questions["target_model"]["criteria"]
    state = _project_state(request.get("messages"), state_max)
    if not state:
        _say("skip: empty state projection (turn=%s)" % turn_id, log_enabled)
        return None

    t0 = time.perf_counter()
    try:
        body = _post_laya(laya_url, laya_model, state, questions, timeout_s)
    except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, OSError, ValueError, json.JSONDecodeError) as exc:
        # Fail-open: Laya down/slow/malformed → keep whatever Hermes has.
        _say("Laya decision failed (%s: %s); leaving request unchanged" % (type(exc).__name__, exc), log_enabled)
        return None
    ms = (time.perf_counter() - t0) * 1000.0

    choice, conf = _extract_choice(body)
    probs = ((body.get("answers") or {}).get("target_model") or {}).get("probabilities")
    if not choice or choice not in criteria:
        _say("invalid choice %r (conf=%.3f, %dms); leaving request unchanged" % (choice, conf, ms), log_enabled)
        return None
    if conf < gate:
        _say("below gate: chose %s conf=%.3f < %.3f (%dms); keeping %s" % (choice, conf, gate, ms, context_model), log_enabled)
        return None

    if not sticky:
        if choice == context_model:
            _say("already on pick: %s conf=%.3f (%dms)" % (choice, conf, ms), log_enabled)
            return None
        if dry_run:
            _say("dry-run: would rewire %s -> %s conf=%.3f (%dms)" % (context_model, choice, conf, ms), log_enabled)
            return None
        request["model"] = choice
        _say(
            "routed: %s -> %s conf=%.3f (%dms, %d chars, session=%s turn=%s)"
            % (context_model, choice, conf, ms, len(state), session_id, turn_id),
            log_enabled,
        )
        return {
            "request": request,
            "source": "laya-router",
            "reason": "laya chose %s (conf=%.3f)" % (choice, conf),
        }

    # Sticky session: resolve the effective target against the session route.
    costs = _load_costs(costs_path)
    ctx_tokens = _estimate_tokens(request.get("messages"))
    session_route = _session_get(_session_route, session_id)
    if session_route is None:
        # No recorded route yet (or state lost): whatever Hermes carries is the warm route.
        session_route = context_model
    last_ctx = _session_get(_session_ctx, session_id)
    last_raw = _session_get(_session_raw, session_id)

    if choice == session_route:
        target, why = choice, "sticky: session pick"
    elif costs is None:
        target, why = choice, "switch: cost table unavailable"
    else:
        allowed, reason = _gate_switch(
            choice, conf, ctx_tokens, last_ctx, last_raw, costs,
            free_tokens, max_cost_usd, max_burn, conf_gate,
        )
        if allowed:
            target, why = choice, "switch: " + reason
        else:
            target, why = session_route, "kept sticky: " + reason
            # A cost-vetoed pick (not a cost-unknown one) gets one more chance:
            # the highest-probability runner-up whose re-read is cheap here.
            if substitute and not reason.startswith("cost unknown"):
                sub = _pick_substitute(
                    probs, choice, ctx_tokens, last_ctx, last_raw, costs,
                    free_tokens, max_cost_usd, max_burn,
                )
                if sub and sub != session_route:
                    target, why = sub, "substitute: %s (top %s vetoed: %s)" % (sub, choice, reason)

    if dry_run:
        # Dry-run never mutates routing state: report, do not commit.
        _say(
            "dry-run: %s -> %s conf=%.3f (%dms, ctx~%dk tok, %s)"
            % (context_model, target, conf, ms, ctx_tokens // 1000, why),
            log_enabled,
        )
        return None

    _bounded_set(_session_raw, session_id, choice, _session_lock, _MAX_TRACKED_SESSIONS)
    _bounded_set(_session_ctx, session_id, ctx_tokens, _session_lock, _MAX_TRACKED_SESSIONS)
    _bounded_set(_session_route, session_id, target, _session_lock, _MAX_TRACKED_SESSIONS)
    _turn_route_set(turn_id, target)

    if decisions_on:
        _log_decision(decisions_path, {
            "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "session": session_id,
            "turn": turn_id,
            "ctx_tokens": ctx_tokens,
            "pick": choice,
            "target": target,
            "conf": round(conf, 4),
            "ms": int(ms),
            "reason": why,
            "state": state[:_DECISION_STATE_CHARS],
        })

    if target == context_model:
        _say("already on pick: %s conf=%.3f (%dms, %s)" % (target, conf, ms, why), log_enabled)
        return None
    request["model"] = target
    if per_model_header:
        _rewrite_session_header(request, target)
    _say(
        "routed: %s -> %s conf=%.3f (%dms, %d chars, ctx~%dk tok, %s, session=%s turn=%s)"
        % (context_model, target, conf, ms, len(state), ctx_tokens // 1000, why, session_id, turn_id),
        log_enabled,
    )
    return {
        "request": request,
        "source": "laya-router",
        "reason": "laya chose %s (conf=%.3f, %s)" % (target, conf, why),
    }


def _estimate_allowance(model: str, fields: dict, costs) -> float | None:
    """Dollars at catalog prices from real token counts — only when the relay
    reports none itself. Labeled estimated in the meter; token counts stay
    measured either way."""
    if not isinstance(costs, dict):
        return None
    info = costs.get(model)
    if not isinstance(info, dict) or info.get("input") is None:
        return None
    est = 0.0
    in_t = fields.get("input")
    if in_t:
        est += in_t / 1_000_000.0 * float(info["input"])
    cr = fields.get("cache_read")
    if cr and info.get("cache_read") is not None:
        est += cr / 1_000_000.0 * float(info["cache_read"])
    out_t = fields.get("output")
    if out_t and info.get("output") is not None:
        est += out_t / 1_000_000.0 * float(info["output"])
    return est if est > 0 else None


def _meter_response(kind: str, ctx, **kwargs) -> None:
    """Shared post-response metering for main-loop and auxiliary attempts."""
    global _meter_debug_done
    if not bool(_get(ctx, "meter_allowance", True)):
        return
    log_enabled = bool(_get(ctx, "log", True))
    usage = kwargs.get("usage")
    if kwargs.get("error") and not usage:
        return
    session_id = str(kwargs.get("session_id") or "")
    model = str(kwargs.get("response_model") or kwargs.get("model") or "unknown")
    if _get(ctx, "meter_debug", False) and not _meter_debug_done:
        _meter_debug_done = True
        try:
            _say("meter payload keys: %s" % sorted(kwargs.keys()), log_enabled)
            _say("meter usage: %s" % json.dumps(usage, default=str)[:600], log_enabled)
            resp = kwargs.get("response")
            if isinstance(resp, dict):
                _say("meter response keys: %s" % sorted(resp.keys()), log_enabled)
                _say("meter response usage: %s" % json.dumps(resp.get("usage"), default=str)[:600], log_enabled)
        except Exception:
            pass
    fields = _extract_usage(usage)
    # The relay's allowance envelope may ride inside the sanitized response
    # payload rather than the top-level usage — read it from there too.
    resp = kwargs.get("response")
    if isinstance(resp, dict) and (fields.get("allowance") is None or fields.get("cost") is None):
        try:
            rfields = _extract_usage(resp.get("usage"))
        except Exception:
            rfields = {}
        if fields.get("allowance") is None:
            fields["allowance"] = rfields.get("allowance")
        if fields.get("cost") is None:
            fields["cost"] = rfields.get("cost")
    estimated = False
    if fields.get("allowance") is None:
        try:
            costs = _load_costs(str(_get(ctx, "costs_file", "") or ""))
        except Exception:
            costs = None
        est = _estimate_allowance(model, fields, costs)
        if est is not None:
            fields["allowance"] = est
            estimated = True
    entry = _meter_add(session_id, model, fields, estimated)
    path = str(_get(ctx, "meter_file", "") or "") or _DEFAULT_METER_FILE
    _meter_save(path)
    tag = "aux:%s" % (kwargs.get("aux_task") or "?") if kind == "aux" else "main"
    _say(
        "meter: %s [%s] req=%d sess_allowance=%s in=%s out=%s cache_read=%s cache_write=%s"
        % (model, tag, entry["requests"],
           "$%.5f%s" % (entry["allowance"], " est" if entry["estimated"] else ""),
           entry["input"], entry["output"], entry["cache_read"], entry["cache_write"]),
        log_enabled,
    )


def on_post_api_request(**kwargs):
    """Observer: meter each main-loop provider response (read-only, fail-open)."""
    ctx = kwargs.get("_laya_ctx")
    if ctx is None:
        return
    try:
        _meter_response("main", ctx, **kwargs)
    except Exception as exc:
        _say("meter failed (%s: %s)" % (type(exc).__name__, exc), True)


def on_post_auxiliary_call(**kwargs):
    """Observer: meter auxiliary attempts (titling, compression, vision, ...)."""
    ctx = kwargs.get("_laya_ctx")
    if ctx is None:
        return
    try:
        _meter_response("aux", ctx, **kwargs)
    except Exception as exc:
        _say("meter failed (%s: %s)" % (type(exc).__name__, exc), True)


def register(ctx):
    def _mw(**kwargs):
        kwargs["_laya_ctx"] = ctx
        return on_llm_request(**kwargs)

    ctx.register_middleware("llm_request", _mw)

    register_hook = getattr(ctx, "register_hook", None)
    if callable(register_hook):
        def _obs_api(**kwargs):
            kwargs["_laya_ctx"] = ctx
            return on_post_api_request(**kwargs)

        def _obs_aux(**kwargs):
            kwargs["_laya_ctx"] = ctx
            return on_post_auxiliary_call(**kwargs)

        register_hook("post_api_request", _obs_api)
        register_hook("post_auxiliary_call", _obs_aux)

    log_enabled = bool(_get(ctx, "log", True))
    _say("registered llm_request middleware (questions=%s)" % _DEFAULT_QUESTIONS, log_enabled)
