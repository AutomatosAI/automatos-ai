"""Safe JUnit XML parser for PDLC app checks (PRD-321 US-104).

Blocks XML DOCTYPE, ENTITY, and external entity declarations at the expat parser
level (encoding-independent: blocks UTF-8, UTF-16LE, UTF-16BE, etc.) so untrusted
repository reports can never trigger XXE or entity expansion.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, List, Tuple
from xml.etree import ElementTree as StdET
from xml.parsers import expat as xml_expat

MAX_JUNIT_XML_BYTES = 5 * 1024 * 1024


class JUnitParseError(ValueError):
    """Raised when a JUnit XML report is malformed, oversized, or contains forbidden declarations."""


@dataclass(frozen=True)
class JUnitSummary:
    """Counts and failed test names extracted from a JUnit XML report."""

    tests_run: int
    failures: int
    errors: int
    skipped: int
    failed_tests: Tuple[str, ...]


def _reject_xxe(*_args: Any, **_kwargs: Any) -> int:
    raise JUnitParseError("Refusing JUnit XML with forbidden DOCTYPE or ENTITY declaration.")


def _parse_xml_strict(payload: bytes) -> StdET.Element:
    """Validate via expat with DTD/ENTITY/external-ref handlers hard-blocked (all encodings), then parse."""
    checker = xml_expat.ParserCreate()
    checker.StartDoctypeDeclHandler = _reject_xxe
    checker.EntityDeclHandler = _reject_xxe
    checker.UnparsedEntityDeclHandler = _reject_xxe
    checker.ExternalEntityRefHandler = _reject_xxe
    try:
        checker.Parse(payload, True)
        return StdET.fromstring(payload)
    except JUnitParseError:
        raise
    except Exception as exc:  # noqa: BLE001 — expat and ElementTree raise ExpatError/ParseError
        raise JUnitParseError(f"Invalid JUnit XML: {exc}") from exc


def _local_tag(tag: str) -> str:
    if "}" in tag:
        return tag.rsplit("}", 1)[-1].lower()
    return tag.lower()


def _int_attr(elem: StdET.Element, name: str) -> int:
    raw = elem.attrib.get(name)
    if raw is None or not str(raw).strip():
        return 0
    try:
        val = float(str(raw).strip())
        if not math.isfinite(val):
            return 0
        return max(0, int(val))
    except (ValueError, OverflowError):
        return 0


def _testcase_name(elem: StdET.Element) -> str:
    name = (elem.attrib.get("name") or "").strip()
    classname = (elem.attrib.get("classname") or elem.attrib.get("file") or "").strip()
    if classname and name:
        return f"{classname}::{name}"
    return name or classname or "<unnamed>"


def _child_tags(elem: StdET.Element) -> set[str]:
    return {_local_tag(child.tag) for child in elem}


def _summarize_from_suites(root: StdET.Element) -> JUnitSummary:
    """Fallback when a JUnit report has suite attributes (e.g. tests='0') without <testcase> nodes."""
    suites = [el for el in root.iter() if _local_tag(el.tag) == "testsuite"]
    leaf_suites = [s for s in suites if not any(_local_tag(c.tag) == "testsuite" for c in s)]
    targets = leaf_suites or ([root] if _local_tag(root.tag) in ("testsuite", "testsuites") else [])
    tests_run = sum(_int_attr(s, "tests") for s in targets)
    failures = sum(_int_attr(s, "failures") for s in targets)
    errors = sum(_int_attr(s, "errors") for s in targets)
    skipped = sum(_int_attr(s, "skipped") + _int_attr(s, "disabled") for s in targets)
    return JUnitSummary(tests_run=tests_run, failures=failures, errors=errors, skipped=skipped, failed_tests=())


def _summarize_testcases(testcases: List[StdET.Element]) -> JUnitSummary:
    failures = 0
    errors = 0
    skipped = 0
    failed_names: List[str] = []
    for case in testcases:
        tags = _child_tags(case)
        has_fail = "failure" in tags
        has_err = "error" in tags
        failures += int(has_fail)
        errors += int(has_err)
        if has_fail or has_err:
            failed_names.append(_testcase_name(case))
        elif "skipped" in tags:
            skipped += 1
    return JUnitSummary(
        tests_run=len(testcases),
        failures=failures,
        errors=errors,
        skipped=skipped,
        failed_tests=tuple(dict.fromkeys(failed_names)),
    )


def parse_junit_xml(xml_bytes: bytes) -> JUnitSummary:
    """Parse JUnit XML bytes safely, refusing DOCTYPE/ENTITY declarations in any encoding."""
    if not isinstance(xml_bytes, (bytes, bytearray)) or not bytes(xml_bytes).strip():
        raise JUnitParseError("JUnit XML report is empty.")
    payload = bytes(xml_bytes)
    if len(payload) > MAX_JUNIT_XML_BYTES:
        raise JUnitParseError(f"JUnit XML report exceeds {MAX_JUNIT_XML_BYTES} bytes.")

    root = _parse_xml_strict(payload)
    if _local_tag(root.tag) not in ("testsuite", "testsuites"):
        raise JUnitParseError(f"Unexpected JUnit XML root element <{root.tag}>.")

    testcases = [el for el in root.iter() if _local_tag(el.tag) == "testcase"]
    if not testcases:
        return _summarize_from_suites(root)
    return _summarize_testcases(testcases)
