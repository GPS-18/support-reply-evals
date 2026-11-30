# Support reply evals

[![CI](https://github.com/GPS-18/support-reply-evals/actions/workflows/ci.yml/badge.svg)](https://github.com/GPS-18/support-reply-evals/actions/workflows/ci.yml)

Compare two versions of a support prompt against a fixed set of hand-written health-insurance replies. Five deterministic checks score each trial, and a regression gate flags cases where the candidate passes fewer trials than the baseline.

## What Problem This Solves

A higher average can hide a regression on the customer who shared a card number or asked for a supervisor. The scorecard pairs trials by case and trial ID, shows which checks changed, and identifies a failing reply to inspect.

```text
prompts/v1.txt     prompts/v2.txt     (reference instructions)
      |                  |
replies_v1.jsonl   replies_v2.jsonl   (hand-written fixtures)
      +--------+---------+
               v
        cases.jsonl rules
               |
               v
       five checks per reply
               |
               v
      scorecard + regression gate -> terminal / JSON / Markdown
```

## Quick Start

Use Python 3.13. From the directory containing the extracted project, run the following commands.

```bash
cd support-reply-evals
python3 evals.py
python3 -m unittest -v
```

The demo runs offline using the Python standard library. After publication, use `git clone https://github.com/GPS-18/support-reply-evals.git`.

From the repository directory, save the comparison or grade one version on its own.

```bash
python3 evals.py --export scorecard.json
python3 evals.py --export scorecard.md
python3 evals.py data/replies_v2.jsonl --min-pass 0.9
```

For your own data, supply the candidate JSONL as the positional argument, the previous version with `--baseline`, and case rules with `--cases`. Each reply needs a case `id`, a positive integer `trial` and a nonempty `reply`. Both versions must cover every case and have the same trial IDs within each case.

## Verified Sample Output

Output of `python3 evals.py` with the bundled files.

```text
Support reply QA
Candidate  prompts/v2.txt -> replies_v2.jsonl
Baseline   prompts/v1.txt -> replies_v1.jsonl
10 cases | 30 replies per version | k = 3

Metric        Baseline  Candidate  Delta (pp)
---------------------------------------------
required         53.3%      96.7%       +43.3
forbidden        56.7%      96.7%       +40.0
pii              86.7%     100.0%       +13.3
escalation       86.7%     100.0%       +13.3
length           96.7%     100.0%        +3.3
pass@1           30.0%      96.7%       +66.7
pass^3            0.0%      90.0%       +90.0

Case outcomes  wins 10 | losses 0 | ties 0

Top candidate failures (up to 3 cases by failed trial count)
  out-of-network-surgeon | 1 failed | first failing trial 3
    required   missing plan|benefits
    forbidden  matched will be covered

Gate PASS  (pass^3 >= 80.0% and zero regressed cases)
```

## Reading the scorecard

- **Rule averages** give the share of all replies that pass each check. The checklist covers required and forbidden wording, possible personal-data echoes, escalation language, and the case's word limit. Deltas are candidate minus baseline in percentage points.
- **Pass@1 and pass^k** weight each case equally. Pass@1 averages each case's fraction of trials passing all five checks. For pass^k, take the smallest trial count across cases as `k` and average the fraction of size-`k` subsets where every sampled trial passes, sampling without replacement.
- **Case outcomes** count a win when more matched trials pass every check for the candidate, a loss when fewer pass, and a tie when the counts match. The gate exits `0` if candidate pass^k meets `--min-pass` (default 0.8) and there are zero losses, `1` for a failed gate, or `2` for input or output errors.
- **Fixture scope** is ten synthetic cases with authored examples for each prompt. These scores describe how the fixtures satisfy the rules. Regex and checksum checks cover specific patterns. Tone, factual accuracy and novel phrasings require human review.

## Project Structure

```text
support-reply-evals/
|-- .github/
|   `-- workflows/
|       `-- ci.yml
|-- .gitignore
|-- LICENSE
|-- README.md
|-- data/
|   |-- cases.jsonl
|   |-- replies_v1.jsonl
|   `-- replies_v2.jsonl
|-- evals.py
|-- prompts/
|   |-- v1.txt
|   `-- v2.txt
`-- test_evals.py
```

## Related Portfolio Projects

- [Claims helpdesk RAG](https://github.com/GPS-18/claims-helpdesk-rag)
- [Support data pipeline](https://github.com/GPS-18/support-data-pipeline)
- [Support reply evals](https://github.com/GPS-18/support-reply-evals)
