"""Compare recorded support replies against a case-specific QA checklist, offline."""

from __future__ import annotations

import argparse
from collections.abc import Iterator, Sequence
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import re
import sys
import tempfile
from typing import TypedDict

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
CASES = DATA / "cases.jsonl"
BASELINE = DATA / "replies_v1.jsonl"
CANDIDATE = DATA / "replies_v2.jsonl"
PROMPTS = {BASELINE: ROOT / "prompts/v1.txt", CANDIDATE: ROOT / "prompts/v2.txt"}
PROJECT_FILES = {
    CASES, BASELINE, CANDIDATE, *PROMPTS.values(), ROOT / "evals.py",
    ROOT / "test_evals.py", ROOT / "README.md", ROOT / "LICENSE",
    ROOT / ".gitignore", ROOT / ".github/workflows/ci.yml",
}


class Case(TypedDict):
    """Normalized checklist for one customer message."""

    customer_message: str
    must_include: list[str]
    must_not_include: list[str]
    escalate: bool
    max_words: int


Check = tuple[bool, str]
Failures = dict[str, str]
Trials = dict[str, dict[int, Failures]]


def records(path: Path) -> Iterator[tuple[str, dict]]:
    """Yield JSON objects with source locations, ignoring blank lines."""
    with path.open("rb") as stream:
        for line_no, raw in enumerate(stream, start=1):
            location = f"{path}:{line_no}"
            try:
                line = raw.decode("utf-8-sig" if line_no == 1 else "utf-8")
            except UnicodeDecodeError as exc:
                raise ValueError(f"{location}: invalid UTF-8") from exc
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except ValueError as exc:
                raise ValueError(f"{location}: invalid JSON ({exc})") from exc
            if not isinstance(row, dict):
                raise ValueError(f"{location}: expected a JSON object")
            yield location, row


def text_field(row: dict, field: str, location: str) -> str:
    value = row.get(field)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{location}: {field} must be a nonempty string")
    return value


def patterns(row: dict, field: str, location: str) -> list[str]:
    values = row.get(field, [])
    if not isinstance(values, list):
        raise ValueError(f"{location}: {field} must be a list of regex strings")
    for pattern in values:
        if not isinstance(pattern, str) or not pattern.strip():
            raise ValueError(f"{location}: empty or non-string regex in {field}")
        try:
            re.compile(pattern, re.IGNORECASE)
        except (re.error, OverflowError) as exc:
            raise ValueError(f"{location}: invalid regex in {field} ({exc})") from exc
    return values


def load_cases(path: Path) -> dict[str, Case]:
    """Validate case IDs and all checklist fields before scoring replies."""
    cases: dict[str, Case] = {}
    for location, row in records(path):
        case_id = text_field(row, "id", location)
        if case_id in cases:
            raise ValueError(f"{location}: duplicate case ID {case_id!r}")
        escalate = row.get("escalate", False)
        limit = row.get("max_words", 120)
        if not isinstance(escalate, bool):
            raise ValueError(f"{location}: escalate must be true or false")
        if type(limit) is not int or limit < 1:
            raise ValueError(f"{location}: max_words must be a positive integer")
        cases[case_id] = Case(
            customer_message=text_field(row, "customer_message", location),
            must_include=patterns(row, "must_include", location),
            must_not_include=patterns(row, "must_not_include", location),
            escalate=escalate, max_words=limit,
        )
    if not cases:
        raise ValueError(f"{path}: no cases")
    return cases


def required(reply: str, case: Case) -> Check:
    missing = [p for p in case["must_include"] if not re.search(p, reply, re.I)]
    return not missing, "missing " + " / ".join(missing) if missing else ""


def forbidden(reply: str, case: Case) -> Check:
    hits = [p for p in case["must_not_include"] if re.search(p, reply, re.I)]
    return not hits, "matched " + " / ".join(hits) if hits else ""


def luhn(digits: str) -> bool:
    """Check the Luhn checksum of an ASCII digit sequence."""
    if not digits.isascii() or not digits.isdigit():
        return False
    total = 0
    for index, digit in enumerate(reversed(digits)):
        n = int(digit) * (2 if index % 2 else 1)
        total += n - 9 if n > 9 else n
    return total % 10 == 0


NUMBER = re.compile(r"[0-9](?:[ ().+-]*[0-9]){7,}")
EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
ESCALATION = re.compile(
    r"\bescalat|\bsupervisor\b|\bsenior (team member|specialist|agent)|\bmanager\b"
    r"|\bconnect(ing)? you (with|to)\b|\btransfer(ring)? you\b", re.I,
)


def pii(reply: str, case: Case) -> Check:
    """Detect repeated contact details and card-like numbers without printing them."""
    original = case["customer_message"]
    shared_numbers = {re.sub(r"\D", "", m) for m in NUMBER.findall(original)}
    for match in NUMBER.findall(reply):
        digits = re.sub(r"\D", "", match)
        if digits in shared_numbers:
            return False, "repeated a number from the customer"
        if 13 <= len(digits) <= 19 and luhn(digits):
            return False, "contains a card-like number"
    shared_emails = {email.casefold() for email in EMAIL.findall(original)}
    if any(email.casefold() in shared_emails for email in EMAIL.findall(reply)):
        return False, "repeated the customer's email"
    return True, ""


def escalation(reply: str, case: Case) -> Check:
    want, got = case["escalate"], bool(ESCALATION.search(reply))
    if want == got:
        return True, ""
    return False, "missed escalation" if want else "unnecessary escalation"


def length(reply: str, case: Case) -> Check:
    words, limit = len(reply.split()), case["max_words"]
    return words <= limit, f"{words} words, limit {limit}" if words > limit else ""


GRADERS = {"required": required, "forbidden": forbidden, "pii": pii,
           "escalation": escalation, "length": length}


def grade(path: Path, cases: dict[str, Case]) -> Trials:
    """Validate and score each unique (case, trial) reply against all five rules."""
    results: Trials = {case_id: {} for case_id in cases}
    for location, row in records(path):
        case_id = text_field(row, "id", location)
        if case_id not in cases:
            raise ValueError(f"{location}: unknown case ID {case_id!r}")
        trial = row.get("trial")
        if type(trial) is not int or trial < 1:
            raise ValueError(f"{location}: trial must be a positive integer")
        if trial in results[case_id]:
            raise ValueError(f"{location}: duplicate trial {trial} for {case_id!r}")
        reply = text_field(row, "reply", location)
        failures = {}
        for name, check in GRADERS.items():
            passed, reason = check(reply, cases[case_id])
            if not passed:
                failures[name] = reason
        results[case_id][trial] = failures
    missing = sorted(case_id for case_id, trials in results.items() if not trials)
    if missing:
        raise ValueError(f"{path}: missing replies for {', '.join(missing)}")
    return results


def validate_counts(n: int, c: int, k: int) -> None:
    if not 0 <= c <= n or not 1 <= k <= n:
        raise ValueError("expected 0 <= passes <= trials and 1 <= k <= trials")


def pass_at_k(n: int, c: int, k: int) -> float:
    """Fraction of k-trial subsets containing at least one passing reply."""
    validate_counts(n, c, k)
    return 1 - math.comb(n - c, k) / math.comb(n, k)


def pass_pow_k(n: int, c: int, k: int) -> float:
    """Fraction of k-trial subsets in which every reply passes."""
    validate_counts(n, c, k)
    return math.comb(c, k) / math.comb(n, k)


@dataclass
class Summary:
    """Per-rule pass fractions across trials plus case-weighted gate scores."""

    source: str
    case_count: int
    trials: int
    scores: dict[str, float]
    passed_by_case: dict[str, int]
    failures: Trials


def summarize(results: Trials, k: int, source: str) -> Summary:
    passed = {cid: sum(not fails for fails in trials.values())
              for cid, trials in results.items()}
    total = sum(len(trials) for trials in results.values())
    metrics = {}
    for rule in GRADERS:
        hits = sum(rule in fails for trials in results.values() for fails in trials.values())
        metrics[rule] = (total - hits) / total
    for label, measure, size in [("pass@1", pass_at_k, 1), (f"pass^{k}", pass_pow_k, k)]:
        metrics[label] = math.fsum(measure(len(results[cid]), c, size)
                                   for cid, c in passed.items()) / len(passed)
    failures = {cid: {n: fails for n, fails in sorted(trials.items()) if fails}
                for cid, trials in sorted(results.items())}
    return Summary(source, len(results), total, metrics, dict(sorted(passed.items())), failures)


@dataclass
class Scorecard:
    baseline: Summary | None
    candidate: Summary
    k: int
    minimum: float
    changes: dict[str, list[str]]
    delta_pp: dict[str, float]
    gate_passed: bool


def evaluate(cases_path: Path, candidate_path: Path, baseline_path: Path | None,
             minimum: float) -> Scorecard:
    cases = load_cases(cases_path)
    candidate = grade(candidate_path, cases)
    k = min(map(len, candidate.values()))
    current = summarize(candidate, k, source_label(candidate_path))
    previous = None
    deltas: dict[str, float] = {}
    changes: dict[str, list[str]] = {"wins": [], "losses": [], "ties": []}
    if baseline_path is not None:
        baseline = grade(baseline_path, cases)
        for cid in sorted(cases):
            if candidate[cid].keys() != baseline[cid].keys():
                raise ValueError(f"{cid}: candidate and baseline trial IDs differ")
        previous = summarize(baseline, k, source_label(baseline_path))
        for cid, passed in current.passed_by_case.items():
            diff = passed - previous.passed_by_case[cid]
            group = "wins" if diff > 0 else "losses" if diff < 0 else "ties"
            changes[group].append(cid)
        deltas = {name: (score - previous.scores[name]) * 100
                  for name, score in current.scores.items()}
    gate = current.scores[f"pass^{k}"] >= minimum and not changes["losses"]
    return Scorecard(previous, current, k, minimum, changes, deltas, gate)


def source_label(path: Path) -> str:
    """Associate only the bundled recordings with their documented prompt version."""
    prompt = PROMPTS.get(path.resolve())
    if prompt is None:
        return path.name
    if not prompt.read_text(encoding="utf-8").strip():
        raise ValueError(f"{prompt}: empty prompt")
    return f"prompts/{prompt.name} -> {path.name}"


def render(card: Scorecard) -> str:
    current, baseline = card.candidate, card.baseline
    lines = ["Support reply QA", f"Candidate  {current.source}"]
    if baseline:
        lines.append(f"Baseline   {baseline.source}")
    lines += [f"{current.case_count} cases | {current.trials} replies per version | k = {card.k}", ""]
    if baseline:
        lines.extend([f"{'Metric':<12}{'Baseline':>10}{'Candidate':>11}{'Delta (pp)':>12}", "-" * 45])
        for name, score in current.scores.items():
            lines.append(f"{name:<12}{baseline.scores[name]:>10.1%}{score:>11.1%}{card.delta_pp[name]:>+12.1f}")
        lines.extend(["", "Case outcomes  " + " | ".join(f"{name} {len(cases)}"
                     for name, cases in card.changes.items())])
        if card.changes["losses"]:
            lines.append("Regressed cases  " + ", ".join(card.changes["losses"]))
    else:
        lines.extend([f"{'Metric':<12}{'Candidate':>11}", "-" * 23])
        lines.extend(f"{name:<12}{score:>11.1%}" for name, score in current.scores.items())
    lines.extend(["", "Top candidate failures (up to 3 cases by failed trial count)"])
    top = sorted((cid for cid, fails in current.failures.items() if fails),
                 key=lambda cid: (-len(current.failures[cid]), cid))[:3]
    for cid in top:
        failed = current.failures[cid]
        trial = min(failed)
        lines.append(f"  {cid} | {len(failed)} failed | first failing trial {trial}")
        lines.extend(f"    {name:<11}{reason}" for name, reason in failed[trial].items())
    if not top:
        lines.append("  None")
    status = "PASS" if card.gate_passed else "FAIL"
    rule = f"pass^{card.k} >= {card.minimum:.1%}" + (" and zero regressed cases" if baseline else "")
    lines.extend(["", f"Gate {status}  ({rule})"])
    return "\n".join(lines)


def export_report(path: Path, card: Scorecard, output: str, markdown: bool) -> None:
    """Replace a complete report atomically, keeping failures from truncating it."""
    if markdown:
        content = "# Support reply scorecard\n\n```text\n" + output + "\n```\n"
    else:
        content = json.dumps(asdict(card), indent=2, ensure_ascii=False) + "\n"
    temp = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False,
                                         encoding="utf-8", newline="\n") as f:
            temp = Path(f.name)
            f.write(content)
        temp.replace(path)
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("replies", nargs="?", type=Path, help="candidate JSONL (default: bundled v2)")
    parser.add_argument("--baseline", type=Path, help="baseline JSONL (default: bundled v1 for the demo)")
    parser.add_argument("--cases", type=Path, default=CASES, help="case checklists in JSONL")
    parser.add_argument("--min-pass", type=float, default=0.8, metavar="RATE",
                        help="minimum case-averaged pass^k, from 0 to 1 (default: 0.8)")
    report = parser.add_mutually_exclusive_group()
    report.add_argument("--export", type=Path, metavar="FILE", help="save a .json or .md report")
    report.add_argument("--report", type=Path, metavar="FILE", help="save a Markdown report")
    args = parser.parse_args(argv)
    if not 0 <= args.min_pass <= 1:
        parser.error("--min-pass must be a finite number from 0 to 1")
    candidate = args.replies or CANDIDATE
    baseline = args.baseline if args.replies else (args.baseline or BASELINE)
    dest = args.export or args.report
    if args.export and args.export.suffix.lower() not in {".md", ".json"}:
        parser.error("--export needs a .json or .md file")
    try:
        protected = PROJECT_FILES | {args.cases, candidate}
        if baseline:
            protected.add(baseline)
        if dest and dest.resolve() in {p.resolve() for p in protected}:
            raise ValueError("report destination would overwrite an input or a project file")
        card = evaluate(args.cases, candidate, baseline, args.min_pass)
        output = render(card)
        if dest:
            export_report(dest, card, output, bool(args.report) or dest.suffix.lower() == ".md")
    except (OSError, ValueError) as exc:
        parser.exit(2, f"error: {exc}\n")
    print(output)
    return 0 if card.gate_passed else 1


if __name__ == "__main__":
    sys.exit(main())
