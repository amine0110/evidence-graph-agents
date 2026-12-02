# vendor

Copies of the LLM context protocol code (changes listed below) (repo llm-context-protocol, commit 9990b22,
after freeze tag frozen-2026-10-31-n2), so C2 prompts and label probabilities are computed
exactly as in that study:

| file | source | sha256 of the source |
|---|---|---|
| run.py | lcp/run.py | 8abbb60f67feb6c152b1792e194ae5d70f424d0d291226f75a2be8ba423eaa53 |
| score.py | lcp/score.py | 241b22d55c161c0c87236b8ed4d61b4feba3700d5fa113931bfe2bbaa965583a |
| prompts.py | lcp/prompts.py, neutral prompt and renderer only (M4c, paraphrase and conflict-aware prompts removed) | b8bc91931164e6629f02bb382a0f2cf1238ec979b0e5def45460008936f03b9f |
| lcp_analyze.py | lcp/analyze.py; only the `from .paths import ...` line replaced by `SEED = 17`; C2 imports its metric, bootstrap, McNemar, Holm and loading functions | 6ff4206b9be020766249ce9e6c74af763906fc7b3727d90f79c7ca62f0e0b3dc |

`packs.py --check-lcp` verifies that C2's R0 and R5 (k = 1) prompts are byte-identical to the
protocol's C0 and C8 prompts.
