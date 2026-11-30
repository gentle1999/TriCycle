"""Dependency-light source provenance shared by profiles and precursor caches."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any


def implementation_binding() -> dict[str, Any]:
    root = Path(__file__).parent.parent
    files = [root / "product_backward.py", *sorted((root / "product_geometry").glob("*.py"))]
    return {
        "name": "tricycle_reactionopt.product_geometry",
        "source_sha256": {
            str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in files
        },
    }
