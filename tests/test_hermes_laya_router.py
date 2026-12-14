"""Plain-assert suite for the hermes-laya-router plugin.

No Hermes install and no model weights are needed: the middleware is pure
Python over dictionaries, and `_post_laya` is patched with a canned decision.

Run from the repo root:  python3 tests/test_hermes_laya_router.py
"""
import importlib.util
import json
import os
import sys
import tempfile
import threading
import urllib.error

PASS, FAIL = [], []

PLUGIN_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "__init__.py",
)
_spec = importlib.util.spec_from_file_location("hermes_laya_router", PLUGIN_PATH)
plug = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(plug)


def check(name, got, want):
    ok = got == want
    print("%-58s %s" % (name, "ok" if ok else "FAIL"))
    (PASS if ok else FAIL).append(name)
    if not ok:
        print("     got:  %r" % (got,))
        print("     want: %r" % (want,))


class Ctx:
    """Minimal Hermes plugin context."""

    def __init__(self, cfg):
        self.cfg = cfg
        self.mw = None
        self.hooks = {}

    def get_config(self, key, default=None):
        return self.cfg.get(key, default)

    def register_middleware(self, name, fn):
        self.mw = fn

    def register_hook(self, name, fn):
        self.hooks[name] = fn


def reset_state():
    for store in (plug._turn_primary, plug._turn_route):
        store.clear()
    for store in (plug._session_route, plug._session_raw, plug._session_ctx):
        store.clear()
    plug._questions_cache.clear()
    plug._costs_cache.clear()
    with plug._meter_lock:
        plug._meter.clear()
    plug._meter_debug_done = False
    plug._meter_warned = False


class Laya:
    """Canned decision source: counts calls, returns scripted (choice, conf)."""

    def __init__(self):
        self.script = []
        self.calls = 0
        self.orig = plug._post_laya
        plug._post_laya = self._fake

    def _fake(self, *a, **kw):
        self.calls += 1
        item = self.script.pop(0) if self.script else ("cheap-m", 0.9)
        if len(item) == 3:
            choice, conf, probs = item
        else:
            choice, conf, probs = item[0], item[1], None
        ans = {"choice": choice, "answer_confidence": conf}
        if probs is not None:
            ans["probabilities"] = probs
        return {
            "answers": {"target_model": ans},
            "usage": {"state_tokens_dropped": 0, "truncated": False, "truncated_questions": []},
        }

    def restore(self):
        plug._post_laya = self.orig

    def queue(self, *pairs):
        self.script = list(pairs)


def fixtures():
    """Temp questions + costs files with three priced models + one cap-less."""
    tmp = tempfile.mkdtemp(prefix="laya-plugin-test-")
    qpath = os.path.join(tmp, "questions.json")
    with open(qpath, "w", encoding="utf-8") as f:
        json.dump({
            "target_model": {
                "type": "choice",
                "instructions": "pick one",
                "criteria": {
                    "cheap-m": "cheap everyday work",
                    "mid-m": "mid-tier work",
                    "pricey-m": "expensive hard tasks",
                    "capless-m": "no monthly cap on record",
                },
            }
        }, f)
    cpath = os.path.join(tmp, "model-costs.json")
    with open(cpath, "w", encoding="utf-8") as f:
        json.dump({
            "source": "test",
            "models": {
                "cheap-m": {"input": 0.15, "output": 0.60, "cache_read": 0.003, "cap": 100, "training": False},
                "mid-m": {"input": 1.4, "output": 4.40, "cache_read": 0.26, "cap": 200, "training": False},
                "pricey-m": {"input": 4.0, "output": 15.0, "cache_read": 0.2, "cap": 15, "training": False},
                "capless-m": {"input": 4.0, "output": 15.0, "cache_read": 0.2, "training": False},
            },
        }, f)
    return qpath, cpath


def ctx_with(qpath, cpath, **over):
    tmp = os.path.dirname(qpath)
    cfg = {
        "questions_file": qpath,
        "costs_file": cpath,
        "log": False,
        "sticky": True,
        "timeout_s": 1.0,
        # keep test writes out of the real ~/.hermes
        "meter_file": os.path.join(tmp, "allowance.json"),
        "decision_log_file": os.path.join(tmp, "decisions.jsonl"),
    }
    cfg.update(over)
    ctx = Ctx(cfg)
    plug.register(ctx)
    return ctx


def call(ctx, session, turn, model="default-m", messages=None, headers=None, **over):
    """One middleware call; returns (raw return value, effective request).

    The plugin rewrites a copy of the request, so the effective request is
    the one it returns, or the untouched input when it passes through.
    """
    kw = dict(over)
    req = {"model": model, "messages": messages or [{"role": "user", "content": "fix the bug"}]}
    if headers is not None:
        req["extra_headers"] = dict(headers)
    out = ctx.mw(session_id=session, turn_id=turn, model=model, request=req, **kw)
    eff = out["request"] if isinstance(out, dict) and isinstance(out.get("request"), dict) else req
    return out, eff


def msg(n_tokens):
    return [{"role": "user", "content": "x" * (n_tokens * 4)}]


def main():
    qpath, cpath = fixtures()

    # --- turn-start-only decisions -------------------------------------------
    reset_state()
    laya = Laya()
    laya.queue(("cheap-m", 0.9))
    ctx = ctx_with(qpath, cpath)
    out, req = call(ctx, "s1", "t1")
    check("turn 1 rewrites to the pick", req["model"], "cheap-m")
    out, req = call(ctx, "s1", "t1")  # follow-up, hermes reverted to default
    check("follow-up re-applies turn route", req["model"], "cheap-m")
    out, req = call(ctx, "s1", "t1", model="cheap-m")  # follow-up already on route
    check("follow-up on route passes through", req["model"], "cheap-m")
    check("one laya call for the whole turn", laya.calls, 1)

    # --- sticky session: same pick next turn re-routes again ------------------
    reset_state()
    laya = Laya()
    laya.queue(("cheap-m", 0.9))
    ctx = ctx_with(qpath, cpath)
    call(ctx, "s1", "t1")
    laya.queue(("cheap-m", 0.9))
    out, req = call(ctx, "s1", "t2")
    check("sticky: session pick re-applied on turn 2", req["model"], "cheap-m")
    check("one laya call per turn", laya.calls, 2)

    # --- gate rule 2: cheap re-read allowed at big context -------------------
    reset_state()
    laya = Laya()
    laya.queue(("cheap-m", 0.9))
    ctx = ctx_with(qpath, cpath)
    call(ctx, "s1", "t1", messages=msg(1))
    laya.queue(("mid-m", 0.9))
    # 20k tokens x $1.4/M = $0.028 <= $0.05: allowed
    out, req = call(ctx, "s1", "t2", messages=msg(20_000))
    check("cheap re-read switch allowed", req["model"], "mid-m")

    # --- gate: expensive big-context switch kept sticky ------------------------
    # pins the gate threshold explicitly: the scenario tests gate LOGIC, not the
    # default (which is 0.50 for the phase-2 cheap-first router)
    reset_state()
    laya = Laya()
    laya.queue(("cheap-m", 0.9))
    ctx = ctx_with(qpath, cpath, switch_max_cost_usd=0.05)
    call(ctx, "s1", "t1", messages=msg(1))
    laya.queue(("pricey-m", 0.9))
    # 100k tokens x $4/M = $0.40 > $0.05, first expensive pick: kept
    out, req = call(ctx, "s1", "t2", messages=msg(100_000))
    check("one-off expensive pick kept sticky", req["model"], "cheap-m")
    # repeated pick, conf 0.5 < gate 0.85: still kept
    laya.queue(("pricey-m", 0.5))
    out, req = call(ctx, "s1", "t3", messages=msg(100_000))
    check("repeated pick below conf gate kept", req["model"], "cheap-m")
    # repeated pick, conf 0.9 >= 0.85: allowed
    laya.queue(("pricey-m", 0.9))
    out, req = call(ctx, "s1", "t4", messages=msg(100_000))
    check("persistent confident pick switches", req["model"], "pricey-m")

    # --- burn gate (defaults: max_cost 0.50, max_burn 0.002) ---------------------
    # 100k tok x $4/M = $0.40 <= $0.50 dollars, BUT 0.1 x 4/15 = 0.0267 > 0.002
    # of the target's $15 cap: a low-cap premium is vetoed even when dollars
    # look small (the ds-pro-at-130k incident).
    reset_state()
    laya = Laya()
    laya.queue(("cheap-m", 0.9))
    ctx = ctx_with(qpath, cpath)
    call(ctx, "s1", "t1", messages=msg(1))
    laya.queue(("pricey-m", 0.9))
    out, req = call(ctx, "s1", "t2", messages=msg(100_000))
    check("burn gate vetoes low-cap premium despite cheap dollars", req["model"], "cheap-m")
    # the same premium pick, repeated with conf 0.9 >= 0.85: rule 4 lets it in
    laya.queue(("pricey-m", 0.9))
    out, req = call(ctx, "s1", "t3", messages=msg(100_000))
    check("persistent confident premium pick still switches", req["model"], "pricey-m")

    # 250k tok x $1.4/M = $0.35 <= $0.50 and 0.25 x 1.4/200 = 0.00175 <= 0.002:
    # the high-cap workhorse enters freely at a context where dollars are big
    # but the allowance cost is small.
    reset_state()
    laya = Laya()
    laya.queue(("cheap-m", 0.9))
    ctx = ctx_with(qpath, cpath)
    call(ctx, "s1", "t1", messages=msg(1))
    laya.queue(("mid-m", 0.9))
    out, req = call(ctx, "s1", "t2", messages=msg(250_000))
    check("burn gate allows high-cap workhorse at big context", req["model"], "mid-m")

    # cap-less cost entry: burn unknown -> the dollar ceiling decides alone
    reset_state()
    laya = Laya()
    laya.queue(("cheap-m", 0.9))
    ctx = ctx_with(qpath, cpath)
    call(ctx, "s1", "t1", messages=msg(1))
    laya.queue(("capless-m", 0.9))
    out, req = call(ctx, "s1", "t2", messages=msg(100_000))
    check("cap-less entry falls back to the dollar rule", req["model"], "capless-m")

    # --- gate rule 1: small context always switches ---------------------------
    reset_state()
    laya = Laya()
    laya.queue(("cheap-m", 0.9))
    ctx = ctx_with(qpath, cpath)
    call(ctx, "s1", "t1", messages=msg(100_000))
    laya.queue(("pricey-m", 0.4))
    out, req = call(ctx, "s1", "t2", messages=msg(2_000))
    check("small context switches freely", req["model"], "pricey-m")

    # --- gate rule 3: compaction reset ---------------------------------------
    reset_state()
    laya = Laya()
    laya.queue(("cheap-m", 0.9))
    ctx = ctx_with(qpath, cpath)
    call(ctx, "s1", "t1", messages=msg(100_000))
    laya.queue(("pricey-m", 0.4))
    # 40k tokens is >= free_tokens but < 60% of last seen 100k: compaction
    out, req = call(ctx, "s1", "t2", messages=msg(40_000))
    check("compaction allows a free switch", req["model"], "pricey-m")

    # --- unknown target cost: kept sticky --------------------------------------
    reset_state()
    laya = Laya()
    laya.queue(("cheap-m", 0.9))
    ctx = ctx_with(qpath, cpath)
    call(ctx, "s1", "t1", messages=msg(100_000))
    q2 = os.path.join(os.path.dirname(qpath), "q2.json")
    data = json.load(open(qpath, encoding="utf-8"))
    data["target_model"]["criteria"]["mystery-m"] = "not in the cost table"
    with open(q2, "w", encoding="utf-8") as f:
        json.dump(data, f)
    ctx.cfg["questions_file"] = q2
    plug._questions_cache.clear()
    laya.queue(("mystery-m", 0.9))
    out, req = call(ctx, "s1", "t2", messages=msg(100_000))
    check("unknown cost kept sticky", req["model"], "cheap-m")

    # --- missing costs file: degrade to permissive, not to "never route" -------
    reset_state()
    laya = Laya()
    laya.queue(("cheap-m", 0.9))
    ctx = ctx_with(qpath, os.path.join(os.path.dirname(qpath), "nope.json"))
    out, req = call(ctx, "s1", "t1", messages=msg(100_000))
    check("no cost table: big-context first route works", req["model"], "cheap-m")
    plug._costs_cache.clear()
    laya.queue(("mid-m", 0.9))
    out, req = call(ctx, "s1", "t2", messages=msg(100_000))
    check("no cost table: big-context switch allowed", req["model"], "mid-m")

    # --- hands off during hermes fallback -------------------------------------
    reset_state()
    laya = Laya()
    laya.queue(("cheap-m", 0.9))
    ctx = ctx_with(qpath, cpath)
    call(ctx, "s1", "t1")
    out, req = call(ctx, "s1", "t1", model="fallback-m")
    check("fallback attempt hands off", out, None)

    # --- dry run never mutates session state -----------------------------------
    reset_state()
    laya = Laya()
    laya.queue(("cheap-m", 0.9))
    ctx = ctx_with(qpath, cpath, dry_run=True)
    out, req = call(ctx, "s1", "t1")
    check("dry run leaves the request alone", req["model"], "default-m")
    check("dry run records no session route", plug._session_route.get("s1"), None)

    # --- legacy mode (sticky false) --------------------------------------------
    reset_state()
    laya = Laya()
    laya.queue(("cheap-m", 0.9), ("mid-m", 0.9))
    ctx = ctx_with(qpath, cpath, sticky=False)
    out, req = call(ctx, "s1", "t1")
    check("legacy: per-call rewrite", req["model"], "cheap-m")
    out, req = call(ctx, "s1", "t1")
    check("legacy: follow-up re-decides", req["model"], "mid-m")
    check("legacy: two laya calls in one turn", laya.calls, 2)

    # --- fail open when laya is down --------------------------------------------
    reset_state()
    ctx = ctx_with(qpath, cpath)
    orig = plug._post_laya

    def _boom(*a, **kw):
        raise urllib.error.URLError("connection refused")

    plug._post_laya = _boom
    out, req = call(ctx, "s1", "t1")
    plug._post_laya = orig
    check("laya down: request unchanged", req["model"], "default-m")

    # --- thread-safety smoke: bounded stores under concurrent turns -------------
    reset_state()
    laya = Laya()
    laya.queue(("cheap-m", 0.9))
    ctx = ctx_with(qpath, cpath)

    def _hammer(i):
        call(ctx, "s-%d" % (i % 8), "t-%d" % i)

    threads = [threading.Thread(target=_hammer, args=(i,)) for i in range(64)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    check("bounded stores stay under caps", len(plug._turn_route) <= plug._MAX_TRACKED_TURNS, True)

    # --- v3 metering: post_api_request / post_auxiliary_call observers ---------
    reset_state()
    tmp = os.path.dirname(qpath)
    meter_path = os.path.join(tmp, "allowance.json")
    ctx = ctx_with(qpath, cpath)
    check("observers registered", sorted(ctx.hooks), ["post_api_request", "post_auxiliary_call"])
    ctx.hooks["post_api_request"](
        session_id="sm", model="cheap-m",
        usage={"opencode": {"allowance": 0.001,
                            "tokens": {"input": 1200, "output": 300, "cache_read": 8000,
                                       "cache_write_5m": 100, "cache_write_1h": 0}},
               "cost": 0.0},
    )
    entry = plug._meter.get("sm::cheap-m") or {}
    check("meter counts the opencode envelope",
          (entry.get("requests"), entry.get("allowance"), entry.get("input"),
           entry.get("output"), entry.get("cache_read"), entry.get("cache_write")),
          (1, 0.001, 1200, 300, 8000, 100))
    ctx.hooks["post_api_request"](
        session_id="sm", model="cheap-m", response_model="cheap-m",
        usage={"prompt_tokens": 500, "completion_tokens": 100, "cost": 0.004},
    )
    entry = plug._meter.get("sm::cheap-m") or {}
    check("meter falls back to flat usage fields",
          (entry.get("requests"), entry.get("input"), entry.get("output"), round(entry.get("cost"), 4)),
          (2, 1700, 400, 0.004))
    ctx.hooks["post_auxiliary_call"](
        session_id="sm", model="cheap-m", aux_task="titling",
        usage={"prompt_tokens": 50, "completion_tokens": 10, "cost": 0.0001},
    )
    entry = plug._meter.get("sm::cheap-m") or {}
    check("auxiliary attempts are metered too", entry.get("requests"), 3)
    with open(meter_path, encoding="utf-8") as f:
        saved = json.load(f)
    check("meter file persists per session/model",
          saved["sessions"]["sm"]["cheap-m"]["requests"], 3)

    # Hermes-normalized counters (live dump from 2026-12-07): input_tokens
    # excludes cache reads; prompt_tokens is the whole prompt; no allowance.
    reset_state()
    ctx = ctx_with(qpath, cpath)
    ctx.hooks["post_api_request"](
        session_id="sh", model="cheap-m",
        usage={"input_tokens": 344137, "output_tokens": 186, "cache_read_tokens": 7808,
               "cache_write_tokens": 0, "reasoning_tokens": 0, "request_count": 1,
               "prompt_tokens": 351945, "total_tokens": 352131},
    )
    entry = plug._meter.get("sh::cheap-m") or {}
    check("hermes-normalized counters extracted",
          (entry.get("input"), entry.get("output"), entry.get("cache_read"),
           entry.get("cache_write"), entry.get("reasoning")),
          (344137, 186, 7808, 0, 0))
    # no relay allowance -> estimated from token counts x the cost table
    est = 344137 / 1e6 * 0.15 + 7808 / 1e6 * 0.003 + 186 / 1e6 * 0.60
    check("allowance estimated when the relay reports none",
          (round(entry.get("allowance", 0.0), 6), entry.get("estimated")),
          (round(est, 6), True))

    # allowance inside the sanitized response payload beats estimation
    reset_state()
    ctx = ctx_with(qpath, cpath)
    ctx.hooks["post_api_request"](
        session_id="sr", model="cheap-m",
        usage={"input_tokens": 1000, "output_tokens": 50, "prompt_tokens": 1000},
        response={"usage": {"opencode": {"allowance": 0.002}, "cost": 0.0}},
    )
    entry = plug._meter.get("sr::cheap-m") or {}
    check("response-payload allowance preferred over estimation",
          (entry.get("allowance"), entry.get("estimated")),
          (0.002, False))

    # meter off: no accumulation
    reset_state()
    ctx = ctx_with(qpath, cpath, meter_allowance=False)
    ctx.hooks["post_api_request"](session_id="sx", model="cheap-m", usage={"cost": 0.01})
    check("meter disabled leaves the store empty", plug._meter.get("sx::cheap-m"), None)

    # meter_debug one-shot dump flag
    reset_state()
    ctx = ctx_with(qpath, cpath, meter_debug=True)
    check("meter debug flag starts unset", plug._meter_debug_done, False)
    ctx.hooks["post_api_request"](session_id="sd", model="cheap-m", usage={"cost": 0.01})
    ctx.hooks["post_api_request"](session_id="sd", model="cheap-m", usage={"cost": 0.01})
    check("meter debug fires once", plug._meter_debug_done, True)

    # --- v3 decision log --------------------------------------------------------
    reset_state()
    laya = Laya()
    laya.queue(("mid-m", 0.9))
    decisions_path = os.path.join(tmp, "decisions.jsonl")
    with open(decisions_path, "w", encoding="utf-8"):
        pass  # earlier test groups share the default path; judge only this block
    ctx = ctx_with(qpath, cpath)
    call(ctx, "sd1", "td1")
    with open(decisions_path, encoding="utf-8") as f:
        lines = [json.loads(l) for l in f if l.strip()]
    check("decision log records the routed turn",
          (len(lines), lines[-1]["pick"], lines[-1]["target"], lines[-1]["conf"]),
          (1, "mid-m", "mid-m", 0.9))
    check("decision log carries the state", isinstance(lines[-1].get("state"), str), True)
    dry_ctx = ctx_with(qpath, cpath, dry_run=True)
    laya.queue(("mid-m", 0.9))
    call(dry_ctx, "sd1", "td2")
    with open(decisions_path, encoding="utf-8") as f:
        n_after = sum(1 for l in f if l.strip())
    check("dry run adds no decision entry", n_after, 1)

    # --- v3 substitution: vetoed pick -> cheap runner-up ------------------------
    # session settles on cheap-m at small ctx, then the router wants pricey-m at 100k
    reset_state()
    laya = Laya()
    laya.queue(("cheap-m", 0.9))
    ctx = ctx_with(qpath, cpath)
    call(ctx, "ss", "t1", messages=msg(1))
    laya.queue(("pricey-m", 0.5, {"pricey-m": 0.5, "mid-m": 0.3, "cheap-m": 0.2}))
    out, req = call(ctx, "ss", "t2", messages=msg(100_000))
    check("vetoed premium substituted by cheap runner-up", req["model"], "mid-m")
    check("substitute adopted as session route", plug._session_route.get("ss"), "mid-m")
    check("substitute names the vetoed top", "top pricey-m vetoed" in out["reason"], True)

    # no probabilities in the response -> keep sticky (pre-v3 behavior)
    reset_state()
    laya = Laya()
    laya.queue(("cheap-m", 0.9))
    ctx = ctx_with(qpath, cpath)
    call(ctx, "sp", "t1", messages=msg(1))
    laya.queue(("pricey-m", 0.9))
    out, req = call(ctx, "sp", "t2", messages=msg(100_000))
    check("no probabilities: veto keeps sticky", req["model"], "cheap-m")

    # every runner-up either fails or is the session route -> keep sticky
    reset_state()
    laya = Laya()
    laya.queue(("cheap-m", 0.9))
    ctx = ctx_with(qpath, cpath)
    call(ctx, "sq", "t1", messages=msg(1))
    laya.queue(("pricey-m", 0.9, {"pricey-m": 0.6, "cheap-m": 0.4}))
    out, req = call(ctx, "sq", "t2", messages=msg(400_000))
    # mid-tier absent; cheap-m == session route -> not a substitute target
    check("runner-up equals session route: keep sticky", req["model"], "cheap-m")

    # persistent confident premium still wins over substitution
    reset_state()
    laya = Laya()
    laya.queue(("cheap-m", 0.9))
    ctx = ctx_with(qpath, cpath)
    call(ctx, "sr", "t1", messages=msg(1))
    laya.queue(("pricey-m", 0.5, {"pricey-m": 0.5, "mid-m": 0.3}))
    call(ctx, "sr", "t2", messages=msg(100_000))     # first: substituted or vetoed
    laya.queue(("pricey-m", 0.9, {"pricey-m": 0.9, "mid-m": 0.05}))
    out, req = call(ctx, "sr", "t3", messages=msg(100_000))
    check("persistent confident premium wins over substitution", req["model"], "pricey-m")

    # substitution disabled: veto falls back to sticky
    reset_state()
    laya = Laya()
    laya.queue(("cheap-m", 0.9))
    ctx = ctx_with(qpath, cpath, substitute_expensive=False)
    call(ctx, "st", "t1", messages=msg(1))
    laya.queue(("pricey-m", 0.5, {"pricey-m": 0.5, "mid-m": 0.3}))
    out, req = call(ctx, "st", "t2", messages=msg(100_000))
    check("substitution off: veto keeps sticky", req["model"], "cheap-m")

    # --- v3 session-id per model (default OFF) ---------------------------------
    reset_state()
    laya = Laya()
    laya.queue(("cheap-m", 0.9))
    ctx = ctx_with(qpath, cpath)
    out, req = call(ctx, "sh", "t1", headers={"x-opencode-session": "conv-key"})
    check("session-id rewrite off by default",
          req.get("extra_headers", {}).get("x-opencode-session"), "conv-key")

    reset_state()
    laya = Laya()
    laya.queue(("cheap-m", 0.9))
    ctx = ctx_with(qpath, cpath, session_id_per_model=True)
    out, req = call(ctx, "sh", "t1", headers={"x-opencode-session": "conv-key"})
    check("session-id rewritten per model",
          req["extra_headers"]["x-opencode-session"], "conv-key::cheap-m")
    out, req = call(ctx, "sh", "t1", headers={"X-OpenCode-Session": "conv-key"})
    check("mixed-case header key preserved",
          (req["extra_headers"].get("X-OpenCode-Session"),
           "x-opencode-session" in req["extra_headers"]),
          ("conv-key::cheap-m", False))
    out, req = call(ctx, "sh", "t1", headers={"x-opencode-session": "conv-key"})
    check("follow-up re-apply rewrites too",
          req["extra_headers"]["x-opencode-session"], "conv-key::cheap-m")
    out, req = call(ctx, "sh", "t2")
    check("absent header is never fabricated", "extra_headers" in req, False)

    laya.restore()
    print()
    print("passed %d / %d" % (len(PASS), len(PASS) + len(FAIL)))
    return 1 if FAIL else 0


if __name__ == "__main__":
    sys.exit(main())
