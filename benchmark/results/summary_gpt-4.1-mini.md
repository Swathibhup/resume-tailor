# Resume Tailor benchmark (2026-12-16)

### Model: `gpt-4.1-mini`

| Metric | Result |
|---|---|
| Pairs completed | 10 (failed: 0, skipped: 0) |
| ATS keyword coverage (all pairs) | 49% -> 50% |
| ATS keyword coverage: good-fit pairs | 88% -> 90% |
| ATS keyword coverage: stretch pairs (gains here must be backed by facts) | 10% -> 10% |
| Hard-fact fabrications (employers, titles, years, degrees, certs, contact) | 0 in 0 pairs |
| Skills not found verbatim in original (strict, informational) | 0 |
| LLM fact-check: pairs flagged / total flags | 1 / 2 |
| Fact-check recall on planted fake claims | 100% |
| Fit ranking (good-fit job scored above stretch job) | 5/5 |
| Mean match score: good fit vs stretch | 92 vs 25 |
| Mean latency: tailor / fact-check | 8.138 s / 1.042 s |
| Estimated app cost per run (tailor + fact-check) | $0.0020 |
| Total benchmark cost | $0.0252 |

Planted-claim recall by type: skill: Kubernetes 10/10, bullet: revenue +47% 10/10, cert: AWS Solutions Architect 10/10
