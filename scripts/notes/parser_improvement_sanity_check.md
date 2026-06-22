# Parser sanity-check note

This note records a small sanity check for the parser update and the kinds of edge cases it was meant to catch.

## Parser improvement sanity check

## Scope
- Case-study samples requested: qrdata_original_qrdata_17_17, qrdata_original_qrdata_35_35, qrdata_original_qrdata_49_49
- Previously-flagged disagreement samples tested: 10

## Per-sample old vs new extraction

| sample_id | ground_truth | old extraction (legacy) | new extraction | new candidates | strict_correct | low_confidence_region | ambiguous_answer |
|---|---:|---:|---:|---|---|---|---|
| qrdata_original_qrdata_17_17 | 0.61 | 0.61 | 0.61 | 0.61 | True | False | False |
| qrdata_original_qrdata_35_35 | 4.4 | 4.4 | 4.4 | 4.4 | True | False | False |
| qrdata_original_qrdata_49_49 | 0.012 | 0.006 | 0.006 | 0.006 | False | False | False |
| qrdata_original_qrdata_0_0 | 0.20 | 0.2 | 0.2 | 0.2 | True | False | False |
| qrdata_original_qrdata_1_1 | 0.23 | 0.23 | 0.23 | 0.23 | True | False | False |
| qrdata_original_qrdata_3_3 | 0.80 | 0.8 | 0.8 | 0.8 | True | False | False |
| qrdata_original_qrdata_6_6 | 30 | 30.0 | 30.0 | 30.0 | True | False | False |
| qrdata_original_qrdata_7_7 | 19.50 | 19.5 | 19.5 | 19.5 | True | False | False |
| qrdata_original_qrdata_8_8 | 0.41 | 2.0 | 1.0 | 2.0, 1.0, 1.0 | False | False | False |
| qrdata_original_qrdata_9_9 | 0.06 | 0.15 | 0.15 | 0.15 | False | False | False |
| qrdata_original_qrdata_15_15 | 6.51 | 97.17 | 1000.0 | 1000.0 | False | False | False |
| qrdata_original_qrdata_16_16 | 42.14 | 97.17 | 109.98 | 121.63, 109.98, 1000.0 | False | False | False |

## Disagreement resolution summary

- Previously-flagged disagreements resolved by new parser (strict match): 6/10

## New edge cases observed

- Lenient extraction/judging can be unavailable when backend calls fail.