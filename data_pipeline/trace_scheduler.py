from typing import Any, Dict, List, Tuple


def parse_shard_spec(spec: str) -> Tuple[int, int]:
    parts = spec.strip().split("/")
    if len(parts) != 2:
        raise ValueError(f"Invalid shard spec '{spec}' — expected format: INDEX/TOTAL (e.g. 1/4)")

    shard_index = int(parts[0])
    total_shards = int(parts[1])

    if total_shards < 1:
        raise ValueError(f"Total shards must be >= 1, got {total_shards}")
    if shard_index < 1 or shard_index > total_shards:
        raise ValueError(
            f"Shard index must be between 1 and {total_shards}, got {shard_index}"
        )

    return shard_index, total_shards


def shard_examples(
    examples: List[Dict[str, Any]],
    shard_index: int,
    total_shards: int,
) -> List[Dict[str, Any]]:
    n = len(examples)
    if total_shards <= 1:
        return examples

    base_size = n // total_shards
    remainder = n % total_shards

    idx = shard_index - 1
    if idx < remainder:
        start = idx * (base_size + 1)
        end = start + base_size + 1
    else:
        start = remainder * (base_size + 1) + (idx - remainder) * base_size
        end = start + base_size

    return examples[start:end]


import math


def chunk_examples(
    examples: List[Dict[str, Any]],
    chunk_index: int,
    chunk_size: int = 50,
) -> List[Dict[str, Any]]:
    start = chunk_index * chunk_size
    end = start + chunk_size
    return examples[start:end]


def get_num_chunks(total: int, chunk_size: int = 50) -> int:
    return math.ceil(total / chunk_size)
