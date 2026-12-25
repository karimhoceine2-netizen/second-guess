"""Put the exact bugs of the published runs back in data/. Existing files are left alone."""

import gzip

from .build_dataset import TASKS
from .export_results import OUT
from .gate import NIGHTS
from .practice import practice_file

if __name__ == "__main__":
    TASKS.parent.mkdir(exist_ok=True)
    for source, target in (("bugs", TASKS), *((f"practice_{n}", practice_file(n)) for n in range(1, NIGHTS + 1))):
        if target.exists():
            print(f"{target.name} already exists, left alone")
        else:
            target.write_bytes(gzip.decompress((OUT / f"{source}.jsonl.gz").read_bytes()))
            print(f"{target.name} ready")
