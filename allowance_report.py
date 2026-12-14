#!/usr/bin/env python3
"""Report what the laya-router plugin measured on this Hermes host.

Reads the two files the plugin's observers write (both under HERMES_HOME,
so plugin re-copies never wipe them):

    ~/.hermes/laya-allowance.json   per (session, model) allowance + token meters
    ~/.hermes/laya-decisions.jsonl  one line per routed decision

Usage:
    python3 allowance_report.py                     # both reports
    python3 allowance_report.py --meter FILE        # allowance only
    python3 allowance_report.py --decisions FILE     # decisions only

The allowance table settles the Phase-S experiment (does a return to a
recently-used model hit its prefix cache? -> its cache_read counter spikes on
the return call), and the decision conf histogram is the live-distribution
evidence a future retrain decision needs.
Stdlib only.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter
from pathlib import Path

HERMES_HOME = os.path.join(os.path.expanduser("~"), ".hermes")
DEFAULT_METER = os.path.join(HERMES_HOME, "laya-allowance.json")
DEFAULT_DECISIONS = os.path.join(HERMES_HOME, "laya-decisions.jsonl")


def money(x: float) -> str:
    if x >= 0.01:
        return "$%.4f" % x
    return "$%.6f" % x


def report_meter(path: str) -> None:
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        sessions = data.get("sessions") or {}
    except (OSError, ValueError) as exc:
        print("no usable meter file at %s (%s)" % (path, exc))
        return
    per_model: dict[str, dict] = {}
    grand = {"allowance": 0.0, "cost": 0.0, "requests": 0,
             "input": 0, "output": 0, "cache_read": 0, "cache_write": 0}
    for session, models in sorted(sessions.items()):
        print("\nsession %s" % session)
        for model, e in sorted(models.items()):
            print("  %-24s req=%-4d allowance=%s%s in=%-9s out=%-8s cache_read=%s"
                  % (model, e.get("requests", 0), money(e.get("allowance", 0.0)),
                     " (est)" if e.get("estimated") else "",
                     e.get("input"), e.get("output"), e.get("cache_read")))
            agg = per_model.setdefault(model, {"allowance": 0.0, "cost": 0.0, "requests": 0,
                                               "input": 0, "output": 0, "cache_read": 0})
            agg["allowance"] += float(e.get("allowance") or 0.0)
            agg["cost"] += float(e.get("cost") or 0.0)
            agg["requests"] += int(e.get("requests") or 0)
            for k in ("input", "output", "cache_read"):
                agg[k] += int(e.get(k) or 0)
        for e in models.values():
            grand["allowance"] += float(e.get("allowance") or 0.0)
            grand["cost"] += float(e.get("cost") or 0.0)
            grand["requests"] += int(e.get("requests") or 0)
            for k in ("input", "output", "cache_read", "cache_write"):
                grand[k] += int(e.get(k) or 0)
    print("\nper model (all sessions)")
    for model, agg in sorted(per_model.items(), key=lambda kv: -kv[1]["allowance"]):
        print("  %-24s req=%-4d allowance=%s list_cost=%s cache_read=%s"
              % (model, agg["requests"], money(agg["allowance"]),
                 money(agg["cost"]), agg["cache_read"]))
    print("\ntotal: %d requests, allowance %s (list cost %s), in=%d out=%d cache_read=%d cache_write=%d"
          % (grand["requests"], money(grand["allowance"]), money(grand["cost"]),
             grand["input"], grand["output"], grand["cache_read"], grand["cache_write"]))


def report_decisions(path: str) -> None:
    rows = []
    try:
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        rows.append(json.loads(line))
                    except ValueError:
                        pass
    except OSError as exc:
        print("no usable decisions file at %s (%s)" % (path, exc))
        return
    if not rows:
        print("decisions file %s is empty" % path)
        return
    buckets = Counter()
    picks = Counter()
    targets = Counter()
    substitutes = 0
    vetoed = 0
    for r in rows:
        conf = float(r.get("conf") or 0.0)
        if conf >= 0.85:
            buckets["conf >= 0.85"] += 1
        elif conf >= 0.6:
            buckets["0.60 - 0.85"] += 1
        elif conf >= 0.3:
            buckets["0.30 - 0.60"] += 1
        else:
            buckets["< 0.30"] += 1
        picks[r.get("pick") or "?"] += 1
        targets[r.get("target") or "?"] += 1
        reason = str(r.get("reason") or "")
        if reason.startswith("substitute:"):
            substitutes += 1
        elif reason.startswith("kept sticky"):
            vetoed += 1
    print("\ndecisions: %d (turn-start router calls)" % len(rows))
    print("conf histogram (live distribution — retrain evidence):")
    for label in ("conf >= 0.85", "0.60 - 0.85", "0.30 - 0.60", "< 0.30"):
        n = buckets[label]
        print("  %-14s %4d  (%.0f%%)" % (label, n, 100.0 * n / len(rows)))
    print("router picks:  " + ", ".join("%s x%d" % kv for kv in picks.most_common()))
    print("effective:    " + ", ".join("%s x%d" % kv for kv in targets.most_common()))
    print("substituted: %d, vetoed-kept-sticky: %d" % (substitutes, vetoed))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--meter", default=DEFAULT_METER, help="laya-allowance.json path")
    ap.add_argument("--decisions", default=DEFAULT_DECISIONS, help="laya-decisions.jsonl path")
    ap.add_argument("--only", choices=("meter", "decisions"), help="report just one file")
    args = ap.parse_args()
    if args.only in (None, "meter"):
        report_meter(args.meter)
    if args.only in (None, "decisions"):
        report_decisions(args.decisions)
    return 0


if __name__ == "__main__":
    sys.exit(main())
