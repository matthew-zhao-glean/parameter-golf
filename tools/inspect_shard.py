#!/usr/bin/env python3
from __future__ import annotations

import argparse
import random
from pathlib import Path

import numpy as np
import sentencepiece as spm


HEADER_INTS = 256
HEADER_BYTES = HEADER_INTS * np.dtype("<i4").itemsize


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Inspect Parameter Golf token shard files.")
    parser.add_argument("--file", type=Path, required=True, help="Path to a shard .bin file.")
    parser.add_argument(
        "--tokenizer",
        type=Path,
        default=Path("data/tokenizers/fineweb_1024_bpe.model"),
        help="SentencePiece model used to decode token IDs.",
    )
    parser.add_argument("--start", type=int, default=0, help="Start token offset inside the shard payload.")
    parser.add_argument("--count", type=int, default=96, help="Number of tokens to decode.")
    parser.add_argument("--random", action="store_true", help="Choose a random start offset.")
    parser.add_argument("--seed", type=int, default=1337, help="Random seed used with --random.")
    parser.add_argument("--show-ids", action="store_true", help="Print token IDs.")
    parser.add_argument("--show-pieces", action="store_true", help="Print SentencePiece pieces.")
    parser.add_argument("--header-only", action="store_true", help="Only print shard header metadata.")
    return parser.parse_args()


def load_header(path: Path) -> np.ndarray:
    header = np.fromfile(path, dtype="<i4", count=HEADER_INTS)
    if header.size != HEADER_INTS:
        raise ValueError(f"Short header in {path}")
    return header


def load_tokens(path: Path) -> np.ndarray:
    return np.fromfile(path, dtype="<u2", offset=HEADER_BYTES)


def main() -> None:
    args = parse_args()
    shard_path = args.file.resolve()
    tokenizer_path = args.tokenizer.resolve()

    if not shard_path.is_file():
        raise SystemExit(f"Shard file not found: {shard_path}")
    if not tokenizer_path.is_file():
        raise SystemExit(f"Tokenizer model not found: {tokenizer_path}")

    header = load_header(shard_path)
    print(f"file: {shard_path}")
    print(f"magic: {int(header[0])}")
    print(f"version: {int(header[1])}")
    print(f"num_tokens: {int(header[2])}")

    if args.header_only:
        return

    tokens = load_tokens(shard_path)
    if tokens.size == 0:
        raise SystemExit(f"No token payload found in {shard_path}")

    start = args.start
    if args.random:
        rng = random.Random(args.seed)
        max_start = max(tokens.size - args.count, 0)
        start = rng.randint(0, max_start)
    start = max(0, min(start, max(tokens.size - 1, 0)))
    end = min(start + max(args.count, 1), tokens.size)
    sample = tokens[start:end].astype(int).tolist()

    sp = spm.SentencePieceProcessor(model_file=str(tokenizer_path))
    print(f"start: {start}")
    print(f"count: {len(sample)}")

    if args.show_ids:
        print("token_ids:")
        print(sample)
    if args.show_pieces:
        print("pieces:")
        print([sp.id_to_piece(token_id) for token_id in sample])

    print("decoded:")
    print(sp.decode(sample))


if __name__ == "__main__":
    main()
