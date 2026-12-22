"""PRD-312 US-312-07: the labels a telemetry answer's series and rows carry, read over the whole answer.

A chart's legend used to spell every label of every series (``container=payments-worker,
instance=kube-state-metrics.platf...``), cut mid-word. The labels a person reads are now chosen over the whole
answer, never one series alone:

* a label every series shares (the namespace, the job, the scraped endpoint) is left out when another tells the
  series apart;
* a workload's own name (``WORKLOAD_LABELS``) is written alone, without its key: ``payments-worker``;
* two series are never given one label while anything tells them apart: what else differs is added until they do
  not share one, the metric's name last.

``full_labels`` spells every label, as before. The agents' own telemetry reads use it: a label every row shares
(``reason=CrashLoopBackOff``) can be the very thing an agent asked about. Neutral ``Series 1..N`` names (D7) are not
decided here: ``dashboard_tile.telemetry_series_labels`` replaces these labels where an agent may not read the data.
"""
from __future__ import annotations

from typing import Any, Callable, List, Mapping, Sequence, Tuple

NAME_LABEL = "__name__"
NO_LABEL = "series"
# What names a workload, the most readable first: a pod's name ends in a hash, so it is tried last.
WORKLOAD_LABELS: Tuple[str, ...] = ("deployment", "statefulset", "daemonset", "service", "app", "container", "pod")

Metric = Mapping[str, Any]
Labeller = Callable[[Sequence[Metric], str], List[str]]


def _metric_name(metric: Metric, tenant_label: str) -> str:
    """Stripped metric name, or empty when absent, blank, or when ``tenant_label`` itself is ``__name__``."""
    if tenant_label == NAME_LABEL:
        return ""
    raw = metric.get(NAME_LABEL)
    return "" if raw is None else str(raw).strip()


def _own_labels(metric: Metric, tenant_label: str) -> Mapping[str, str]:
    """The series' labels without its metric's name, the locked tenant label (never shown), or empty values."""
    return {
        str(key): str(value).strip()
        for key, value in metric.items()
        if str(key) not in (NAME_LABEL, tenant_label) and value not in (None, "") and str(value).strip()
    }


def _pairs(own: Mapping[str, str], keys: Sequence[str]) -> str:
    return ", ".join(f"{key}={own[key]}" for key in keys if key in own)


def _tells_apart(labels: Sequence[str]) -> bool:
    """Whether every series has a label and no two share one."""
    return all(labels) and len(set(labels)) == len(labels)


def _varying(owned: Sequence[Mapping[str, str]]) -> List[str]:
    """The labels that are not the same on every series, sorted."""
    keys = sorted({key for own in owned for key in own})
    return [key for key in keys if len({own.get(key) for own in owned}) > 1]


def full_labels(metrics: Sequence[Metric], tenant_label: str) -> List[str]:
    """Every label of each series as ``key=value``, or its metric's name when it has none."""
    owned = [_own_labels(metric, tenant_label) for metric in metrics]
    return [_pairs(own, sorted(own)) or _metric_name(metric, tenant_label) or NO_LABEL
            for own, metric in zip(owned, metrics)]


def _one_label(own: Mapping[str, str]) -> str:
    """The workload's name of a series that stands alone ("" when no label names one)."""
    return next((own[key] for key in WORKLOAD_LABELS if own.get(key)), "")


def _candidates(owned: Sequence[Mapping[str, str]], varying: Sequence[str]) -> List[List[str]]:
    """The ways to label the series, the shortest first: one workload label (+ varying non-workload labels),
    then all varying workload labels (+ varying non-workload labels), then everything that differs."""
    workload = [key for key in WORKLOAD_LABELS if key in varying]
    others = [key for key in varying if key not in workload]
    named = [" / ".join(own[key] for key in workload if own.get(key)) for own in owned]
    ways: List[List[str]] = []
    for count in range(len(others) + 1):
        extra = [_pairs(own, others[:count]) for own in owned]
        for key in workload:
            if all(own.get(key) for own in owned):
                ways.append([", ".join(part for part in (own[key], tail) if part) for own, tail in zip(owned, extra)])
        ways.append([", ".join(part for part in parts if part) for parts in zip(named, extra)])
    return [*ways, [_pairs(own, varying) for own in owned]]


def short_labels(metrics: Sequence[Metric], tenant_label: str) -> List[str]:
    """One short label per series, telling each from the others; the full labels when nothing shorter does."""
    if not metrics:
        return []
    owned = [_own_labels(metric, tenant_label) for metric in metrics]
    full = full_labels(metrics, tenant_label)
    if len(metrics) == 1:
        return [_one_label(owned[0]) or full[0]]
    varying = _varying(owned)
    names = [_metric_name(metric, tenant_label) for metric in metrics]
    named = [" ".join(part for part in (name, _pairs(own, varying)) if part) for name, own in zip(names, owned)]
    ways = [*_candidates(owned, varying), names, named]
    return next((labels for labels in ways if _tells_apart(labels)), full)


__all__ = ["Labeller", "WORKLOAD_LABELS", "full_labels", "short_labels"]
