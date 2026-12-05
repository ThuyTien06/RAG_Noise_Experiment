# RAAT Noise Experiment - Pilot Data

## Source
The four input files are from the RAAT benchmark_cache:
- `raw/o.json`: golden context
- `raw/p.json`: golden context plus relevant noise
- `raw/c.json`: golden context plus irrelevant noise
- `raw/f.json`: golden context plus counterfactual noise

## Preparation
- Input size: 3,000 aligned records per file.
- Questions and answers were checked across all four files.
- The first context in p, c and f was checked against the golden context in o.
- Pilot sample size: 20.
- Random seed: 42.
- Sampling: random sample, then sorted by source index for readability.

## Manifest
`manifest_pilot.jsonl` contains one JSON object per pilot example.
The `question_id` is a synthetic identifier based on the source row index.
`source_ids` preserves original context IDs when available. Missing IDs are null.

## Pilot and main test separation
The 20 pilot source indices are recorded in `source_manifest.json`.
They must be excluded from the main evaluation.
The remaining 2,980 source indices are reserved for the main test evaluation.

## Reproducibility
Run `python data/prepare_data.py` from the project root.
The script validates alignment before writing output files.

## Counterfactual source ID limitation
The second context in f.json contains only the text field and does not provide id or psg_id. Therefore, source_ids.counterfactual is null for all selected pilot examples. The original counterfactual text is preserved in the manifest; no source ID has been fabricated.
