import json
import random
import hashlib
from pathlib import Path
from datetime import datetime, timezone

BASE_DIR = Path(__file__).resolve().parent
RAW_DIR = BASE_DIR / "raw"
PILOT_SIZE = 20
SEED = 42
EXPECTED_RECORDS = 3000

FILES = ["o.json", "p.json", "c.json", "f.json"]


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def source_id(context):
    if "id" in context:
        return {"field": "id", "value": context["id"]}
    if "psg_id" in context:
        return {"field": "psg_id", "value": context["psg_id"]}
    return None


def same_golden(a, b):
    return all(a.get(k) == b.get(k) for k in ["id", "title", "text"])


def main():
    datasets = {
        name[0]: load_json(RAW_DIR / name)
        for name in FILES
    }

    for key, records in datasets.items():
        if len(records) != EXPECTED_RECORDS:
            raise ValueError(
                f"{key}.json has {len(records)} records, "
                f"expected {EXPECTED_RECORDS}"
            )

    o, p, c, f = (
        datasets["o"],
        datasets["p"],
        datasets["c"],
        datasets["f"],
    )

    # Validate question, answer and golden-context alignment.
    for i in range(EXPECTED_RECORDS):
        for key, records in [("p", p), ("c", c), ("f", f)]:
            if records[i]["question"] != o[i]["question"]:
                raise ValueError(f"Question mismatch: {key}, row {i}")

            if records[i]["answers"] != o[i]["answers"]:
                raise ValueError(f"Answer mismatch: {key}, row {i}")

            contexts = records[i]["ctx"]
            if not isinstance(contexts, list) or len(contexts) != 2:
                raise ValueError(f"Unexpected context structure: {key}, row {i}")

            if not same_golden(o[i]["ctx"], contexts[0]):
                raise ValueError(f"Golden context mismatch: {key}, row {i}")

        if not isinstance(o[i]["ctx"], dict):
            raise ValueError(f"Unexpected o context structure at row {i}")

    # Select 20 reproducible pilot examples.
    rng = random.Random(SEED)
    selected_indices = sorted(rng.sample(range(EXPECTED_RECORDS), PILOT_SIZE))
    selected_set = set(selected_indices)

    manifest_path = BASE_DIR / "manifest_pilot.jsonl"

    with open(manifest_path, "w", encoding="utf-8") as out:
        for rank, i in enumerate(selected_indices, start=1):
            golden = o[i]["ctx"]
            relevant = p[i]["ctx"][1]
            irrelevant = c[i]["ctx"][1]
            counterfactual = f[i]["ctx"][1]

            record = {
                "question_id": f"raat_test_{i:04d}",
                "source_index": i,
                "pilot_rank": rank,
                "question": o[i]["question"],
                "answers": o[i]["answers"],
                "golden": golden,
                "relevant": relevant,
                "irrelevant": irrelevant,
                "counterfactual": counterfactual,
                "source_ids": {
                    "golden": source_id(golden),
                    "relevant": source_id(relevant),
                    "irrelevant": source_id(irrelevant),
                    "counterfactual": source_id(counterfactual),
                },
            }

            out.write(json.dumps(record, ensure_ascii=False) + "\n")

    # Record source files and reproducibility information.
    source_info = {}
    for name in FILES:
        path = RAW_DIR / name
        source_info[name] = {
            "path": f"raw/{name}",
            "record_count": len(datasets[name[0]]),
            "sha256": sha256(path),
        }

    source_manifest = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "source": "RAAT benchmark_cache",
        "source_files": source_info,
        "total_records": EXPECTED_RECORDS,
        "pilot_size": PILOT_SIZE,
        "random_seed": SEED,
        "sampling_method": "random.Random(42).sample, sorted by source index",
        "pilot_source_indices": selected_indices,
        "main_test_count": EXPECTED_RECORDS - PILOT_SIZE,
        "main_test_excluded_indices": selected_indices,
        "alignment_validation": {
            "question_match": True,
            "answer_match": True,
            "golden_context_match": True,
            "validation_rows": EXPECTED_RECORDS,
        },
        "context_mapping": {
            "golden": "o.json: ctx",
            "relevant": "p.json: ctx[1]",
            "irrelevant": "c.json: ctx[1]",
            "counterfactual": "f.json: ctx[1]",
        },
        "id_policy": (
            "Use id when available, otherwise psg_id. "
            "Do not fabricate source IDs; use null when neither exists."
        ),
        "question_id_policy": (
            "Synthetic identifier based on the zero-based source row index; "
            "not an original dataset ID."
        ),
    }

    with open(BASE_DIR / "source_manifest.json", "w", encoding="utf-8") as out:
        json.dump(source_manifest, out, ensure_ascii=False, indent=2)

    readme = """# RAAT Noise Experiment - Pilot Data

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
"""
    with open(BASE_DIR / "README.md", "w", encoding="utf-8") as out:
        out.write(readme)

    print("Preparation completed.")
    print(f"Pilot examples: {PILOT_SIZE}")
    print(f"Reserved main test examples: {EXPECTED_RECORDS - PILOT_SIZE}")
    print(f"Manifest: {manifest_path}")
    print(f"README: {BASE_DIR / 'README.md'}")
    print(f"Source manifest: {BASE_DIR / 'source_manifest.json'}")


if __name__ == "__main__":
    main()
