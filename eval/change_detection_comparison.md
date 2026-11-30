# Change detection: rules vs LLMs

Scored against the 15 changes built into the synthetic stories. Temperature 0, 3 run(s) per variant; scores are from run 1.

| Measure | Rules (code) | gpt-4o-mini, by date | gpt-4o-mini, by date + notes | gpt-4o-mini, by test | gpt-4o-mini, by test + notes | MedGemma 4B, by test | MedGemma 4B, by test + notes |
|---|---|---|---|---|---|---|---|
| Built-in changes caught (same report) | 15/15 | 6/15 | 5/15 | 6/15 | 6/15 | 0/15 | 0/15 |
| Caught within one report | 15/15 | 10/15 | 8/15 | 8/15 | 8/15 | 0/15 | 0/15 |
| Alerts raised | 62 (1.9 per report) | 21 (0.7 per report) | 16 (0.5 per report) | 19 (0.6 per report) | 12 (0.4 per report) | 0 (0.0 per report) | 0 (0.0 per report) |
| Other alerts (need a human look) | 34 | 12 | 8 | 9 | 5 | 0 | 0 |
| Extra 'worth noting' observations | not possible | 2 | 2 | 5 | 3 | 0 | 0 |
| Wrong or invented numbers | 0 (by construction) | 1 of 64 findings | 1 of 51 findings | 4 of 64 findings | 0 of 46 findings | 0 of 0 findings | 0 of 0 findings |
| Same alerts every run | always | 13/27 | 10/20 | 16/20 | 8/17 | 0/0 | 0/0 |
| Cost | $0 | $0.007 | $0.007 | $0.006 | $0.007 | $0.000 | $0.000 |
| Time | instant | not recorded | not recorded | not recorded | not recorded | 189 s per patient | 223 s per patient |
| Answers cut off (model looped) | never | 0 of 9 | 0 of 9 | 0 of 9 | 0 of 9 | 9 of 9 | 9 of 9 |

Details: `change_detection_rules.md` and `change_detection_llm_<model>_<variant>.md`.
