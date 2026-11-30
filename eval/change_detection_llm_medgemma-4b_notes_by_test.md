# Change detection: MedGemma 4B, by test + notes, run 1

Scored against the 15 changes built into the synthetic patients' stories (`data/synthetic/ground_truth/events.csv`).

| Measure | Result |
|---|---|
| Built-in changes caught (same report) | 0% (0/15) |
| Built-in changes caught (within one report) | 0% (0/15) |
| Alerts raised (report + test pairs) | 0 across 32 reports (0.0 per report) |
| Alerts on the same report as a built-in change, on a related test | 0 |
| Other alerts (need a human look) | 0 |

Findings by type: 

## Missed

- P001 2024-04-06 HBA1C: HbA1c fell from 8.9% to about 7.1% after metformin was started and increased.
- P001 2024-07-01 K: One-off high potassium (about 5.8 mmol/L); back in range at the next test.
- P001 2025-01-02 EGFR: Sudden eGFR drop to about 51 (below range) after gastroenteritis; partly recovered by month 21.
- P001 2025-07-07 HBA1C: HbA1c rose again from about 7.0% to 8.4% between months 15 and 24.
- P001 2025-12-29 HBA1C: HbA1c back to about 7.0% after empagliflozin was added.
- P001 2025-07-07 LDL: LDL fell from about 3.3 to 2.0 mmol/L after atorvastatin was started.
- P002 2024-01-07 LDL: LDL fell from 4.6 to about 3.2 mmol/L after atorvastatin 20 mg was started.
- P002 2024-11-05 ALT: ALT rose above range (about 58 U/L) after the atorvastatin dose increase.
- P002 2025-02-04 ALT: ALT peaked at about 71 U/L; AST also above range.
- P002 2025-02-04 CK: Creatine kinase above range (about 240 U/L).
- P002 2025-05-12 ALT: ALT back in range (about 33 U/L) after switching to rosuvastatin; LDL stayed controlled.
- P003 2024-02-12 TSH: TSH high (about 9.8 mIU/L) and Free T4 low before treatment.
- P003 2024-09-15 TSH: TSH back in range (about 2.4) after dose increases to 100 microgram.
- P003 2025-06-13 TSH: TSH jumped to about 7.6 after a year of stable results, after starting calcium.
- P003 2025-09-09 TSH: TSH back in range (about 3.0) after separating calcium and levothyroxine.

## Other alerts

Not linked to a built-in change. The story only lists the headline changes, so many of
these are real (for example a high result on the first test), and some are noise.

| Report | Test | Found by |
|---|---|---|

## Numbers checked against the data (all runs)

Every value the LLM quoted matches the data.

## Consistency

0 of 0 alerts appeared in all 3 run(s).

## Worth noting (run 1, for a human to judge)

None.

## Every finding (run 1)

| Patient | Date | Test | Kind | LLM's explanation |
|---|---|---|---|---|
