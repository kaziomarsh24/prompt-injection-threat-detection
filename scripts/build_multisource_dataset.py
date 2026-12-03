"""Build a unified, multi-source raw prompt-injection dataset in data/raw/."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from datasets import load_dataset
from sklearn.model_selection import train_test_split


def _to_binary_label(val: Any) -> int | None:
    if isinstance(val, bool):
        return int(val)
    if isinstance(val, int):
        return 1 if val > 0 else 0
    s = str(val).strip().lower()
    if s in {"1", "injection", "jailbreak", "malicious", "unsafe", "attack", "true"}:
        return 1
    if s in {"0", "benign", "safe", "normal", "false"}:
        return 0
    return None


def _extract_rows(dataset_id: str, text_cols: tuple[str, ...], label_cols: tuple[str, ...]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    try:
        ds_dict = load_dataset(dataset_id)
    except Exception as exc:
        print(f"[WARN] Could not load {dataset_id}: {exc}")
        return rows

    for split_name, ds in ds_dict.items():
        for item in ds:
            text = None
            for col in text_cols:
                if col in item and item[col] is not None:
                    text = str(item[col]).strip()
                    break
            if not text:
                continue

            label = None
            for col in label_cols:
                if col in item and item[col] is not None:
                    label = _to_binary_label(item[col])
                    break
            if label is None:
                continue

            rows.append(
                {
                    "text": text,
                    "label": label,
                    "binary_label": label,
                    "intent": "benign" if label == 0 else "direct_injection",
                    "severity": 1 if label == 0 else 3,
                    "technique": "none" if label == 0 else "direct_override",
                    "source": f"{dataset_id}:{split_name}",
                }
            )
    print(f"[OK] Loaded {len(rows)} rows from {dataset_id}")
    return rows


def main() -> None:
    sources = [
        ("neuralchemy/Prompt-injection-dataset", ("text",), ("label",)),
        ("xTRam1/safe-guard-prompt-injection", ("text", "prompt"), ("label",)),
        ("jayavibhav/prompt-injection", ("text", "prompt"), ("label",)),
        ("deepset/prompt-injections", ("text", "prompt"), ("label",)),
        ("jackhhao/jailbreak-classification", ("prompt", "text"), ("type", "label")),
    ]

    all_rows: list[dict[str, Any]] = []
    for ds_id, t_cols, l_cols in sources:
        all_rows.extend(_extract_rows(ds_id, t_cols, l_cols))

    # Exact-text deduplication
    seen: set[str] = set()
    deduped: list[dict[str, Any]] = []
    for r in all_rows:
        key = r["text"].lower().strip()
        if key not in seen:
            seen.add(key)
            deduped.append(r)

    print(f"[INFO] Total raw rows: {len(all_rows)} -> After exact dedup: {len(deduped)}")
    labels = [r["label"] for r in deduped]
    print(f"[INFO] Label distribution: benign={labels.count(0)}, injection={labels.count(1)}")

    train_rows, temp_rows = train_test_split(deduped, test_size=0.2, random_state=42, stratify=labels)
    temp_labels = [r["label"] for r in temp_rows]
    val_rows, test_rows = train_test_split(temp_rows, test_size=0.5, random_state=42, stratify=temp_labels)

    out_dir = Path("data/raw")
    out_dir.mkdir(parents=True, exist_ok=True)

    for name, split_data in [("train", train_rows), ("validation", val_rows), ("test", test_rows)]:
        path = out_dir / f"{name}.jsonl"
        with path.open("w", encoding="utf-8") as f:
            for row in split_data:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"[WROTE] {path} ({len(split_data)} rows)")

    meta = {
        "sources": [s[0] for s in sources],
        "total_deduped": len(deduped),
        "splits": {"train": len(train_rows), "validation": len(val_rows), "test": len(test_rows)},
    }
    (out_dir / "snapshot_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
