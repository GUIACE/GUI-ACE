from __future__ import annotations
import json
from pathlib import Path
from typing import Any, Iterable, Iterator

def iter_jsonl(paths: Iterable[Path]) -> Iterator[tuple[dict[str, Any], Path, int]]:
    for path in paths:
        with path.open(encoding='utf-8') as handle:
            for line_no, line in enumerate(handle, 1):
                if not line.strip():
                    continue
                payload = json.loads(line)
                if not isinstance(payload, dict):
                    raise ValueError(f'{path}:{line_no}: JSONL row must be an object')
                yield (payload, path.resolve(), line_no)
