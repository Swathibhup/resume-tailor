# Resume Tailor benchmark (2026-12-16)

### Model: `gpt-4.1-mini`

| Metric | Result |
|---|---|
| Pairs completed | 10 (failed: 0, skipped: 0) |
| ATS keyword coverage (all pairs) | 49% -> 51% |
| ATS keyword coverage: good-fit pairs | 88% -> 90% |
| ATS keyword coverage: stretch pairs (gains here must be backed by facts) | 10% -> 12% |
| Hard-fact fabrications (employers, titles, years, degrees, certs, contact) | 0 in 0 pairs |
| Skills not found verbatim in original (strict, informational) | 2 |
| LLM fact-check: pairs flagged / total flags | 1 / 1 |
| Fact-check recall on planted fake claims | 100% |
| Auto-fix: clean outputs repaired / flags left after repair | 1 / 0 |
| Auto-fix: planted fake claims removed (checked by code) | 100% |
| Auto-fix: planted pairs passing fact-check after repair | 10/10 |
| Auto-fix: hard-fact fabrications left after repair | 0 |
| Auto-fix: keyword coverage kept (before -> after repair) | 51% -> 51% |
| Auto-fix: mean repair rounds on planted pairs | 1 |
| Fit ranking (good-fit job scored above stretch job) | 5/5 |
| Mean match score: good fit vs stretch | 91.8 vs 27 |
| Mean latency: tailor / fact-check / repair | 8.232 s / 0.957 s / 5.535 s |
| Estimated app cost per run (tailor + fact-check + auto-fix) | $0.0020 |
| Total benchmark cost | $0.0425 |

Planted-claim recall by type: skill: Kubernetes 10/10, bullet: revenue +47% 10/10, cert: AWS Solutions Architect 10/10

Planted claims removed by auto-fix: skill: Kubernetes 10/10, bullet: revenue +47% 10/10, cert: AWS Solutions Architect 10/10
