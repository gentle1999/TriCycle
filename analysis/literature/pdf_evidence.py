"""Extract text and kinetic tables from the Ravasco supporting information.

Requires PyMuPDF in an isolated analysis environment. Character positions are
used because PDF table extraction alone can detach decimals and minus signs.
The output is intermediate evidence, not an automatically accepted dataset.
"""

import argparse
import json
from pathlib import Path

import pymupdf


def extract(pdf: Path, out: Path) -> None:
    document = pymupdf.open(pdf)
    tables = []
    for index in range(19, 31):
        page = document[index]
        for table in page.find_tables().tables:
            rows = []
            for row in table.rows:
                cells = []
                for bbox in row.cells:
                    if bbox is None:
                        cells.append("")
                        continue
                    chars = [
                        char
                        for block in page.get_text("rawdict", clip=bbox)["blocks"]
                        for line in block.get("lines", [])
                        for span in line["spans"]
                        for char in span["chars"]
                    ]
                    chars.sort(key=lambda c: (round(c["origin"][1], 1), c["origin"][0]))
                    cells.append("".join(c["c"] for c in chars).strip())
                rows.append(cells)
            tables.append({"pdf_page": index + 1, "rows": rows})
    out.write_text(json.dumps(tables, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pdf", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    extract(args.pdf, args.out)
