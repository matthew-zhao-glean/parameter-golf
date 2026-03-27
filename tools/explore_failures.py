#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Summarize hard-example diagnostics into actionable failure patterns.")
    parser.add_argument("--diagnostics", type=Path, required=True, help="Path to a diagnostics JSON file.")
    parser.add_argument("--top-n", type=int, default=6, help="Max examples to print.")
    return parser.parse_args()


def classify_example(example: dict[str, object]) -> list[str]:
    target = str(example.get("target_piece", ""))
    prev_piece = str(example.get("prev_piece", ""))
    left = str(example.get("left_context", ""))
    tags: list[str] = []
    merged = f"{left} {prev_piece} {target}"
    if "<0x" in target:
        tags.append("byte_fallback")
    if any(ch.isdigit() for ch in target + prev_piece):
        tags.append("digit_transition")
    if any(ch in target + prev_piece for ch in ['"', "'", "“", "”", "(", ")", ".", "!", "?", ",", ";", ":"]):
        tags.append("punct_or_quote")
    stripped = target.replace("▁", "")
    if stripped and stripped.isalpha() and not target.startswith("▁") and len(stripped) <= 4:
        tags.append("fragment_continuation")
    if re.search(r"[A-Z]", merged):
        tags.append("named_entity_or_titlecase")
    if not tags:
        tags.append("other")
    return tags


def compact_example(example: dict[str, object]) -> str:
    left = str(example.get("left_context", "")).strip()
    prev_piece = str(example.get("prev_piece", "")).strip()
    target = str(example.get("target_piece", "")).strip()
    right = str(example.get("right_context", "")).strip()
    return f"... {left} [{prev_piece}] -> [{target}] {right} ..."


def main() -> None:
    args = parse_args()
    diag_path = args.diagnostics.resolve()
    if not diag_path.is_file():
        raise SystemExit(f"Diagnostics file not found: {diag_path}")
    diag = json.loads(diag_path.read_text(encoding="utf-8"))
    examples = list(diag.get("top_hard_examples", []))
    top_tokens = list(diag.get("top_hard_tokens", []))
    hardest_buckets = list(diag.get("hardest_buckets", []))

    if not examples and not top_tokens:
        print("No hard-example diagnostics available.")
        return

    tag_counts: Counter[str] = Counter()
    tagged_examples: dict[str, list[dict[str, object]]] = defaultdict(list)
    for example in examples:
        tags = classify_example(example)
        for tag in tags:
            tag_counts[tag] += 1
            tagged_examples[tag].append(example)

    print("Failure exploration")
    print(f"- diagnostics: {diag_path}")
    headline = str(diag.get("headline", "")).strip()
    if headline:
        print(f"- headline: {headline}")
    if hardest_buckets:
        print("- hardest buckets:")
        for row in hardest_buckets[:5]:
            print(
                f"  - {row.get('category')}::{row.get('label')} "
                f"avg_bpb={float(row.get('avg_bpb', 0.0)):.3f} count={int(row.get('count', 0))}"
            )
    if top_tokens:
        token_text = ", ".join(str(row.get("piece", "")) for row in top_tokens[:8])
        print(f"- hard tokens: {token_text}")
    if tag_counts:
        print("- recurring patterns:")
        for tag, count in tag_counts.most_common(5):
            print(f"  - {tag}: {count}")
    if examples:
        print("- representative examples:")
        shown = 0
        used = set()
        for tag, _count in tag_counts.most_common():
            for example in tagged_examples[tag]:
                key = int(example.get("index", -1))
                if key in used:
                    continue
                used.add(key)
                tags = ",".join(classify_example(example))
                print(
                    f"  - tags={tags} loss={float(example.get('loss', 0.0)):.3f} "
                    f"bpb={float(example.get('bpb_contrib', 0.0)):.3f} :: {compact_example(example)}"
                )
                shown += 1
                if shown >= args.top_n:
                    return


if __name__ == "__main__":
    main()
