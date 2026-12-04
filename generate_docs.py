"""Generate HTML API documentation for the project modules with pydoc.

Usage::

    python generate_docs.py            # writes docs/api/<module>.html

The pages can be published with GitHub Pages from the ``docs/`` folder.
"""

import argparse
import os
import pydoc
import re
from pathlib import Path

MODULES = ["build_dataset", "train", "evaluate", "detect_video", "generate_docs"]


def generate(out_dir: Path, modules: list[str] = MODULES) -> list[Path]:
    """Write one pydoc HTML page per module plus an index page.

    Args:
        out_dir: Folder to write the HTML files into.
        modules: Module names to document.

    Returns:
        Paths of the written files.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    cwd = os.getcwd()
    os.chdir(out_dir)  # pydoc.writedoc writes into the current directory
    try:
        for name in modules:
            pydoc.writedoc(name)
            page = out_dir / f"{name}.html"
            # Replace the machine-specific source file link with the file name
            html = page.read_text(encoding="utf-8")
            html = re.sub(r'<a href="file:[^"]*">([^<]*)</a>',
                          lambda m: Path(m.group(1)).name, html)
            page.write_text(html, encoding="utf-8")
            written.append(page)
    finally:
        os.chdir(cwd)

    links = "\n".join(f'<li><a href="{m}.html">{m}</a></li>' for m in modules)
    index = out_dir / "index.html"
    index.write_text(
        "<!DOCTYPE html><html><head><meta charset='utf-8'>"
        "<title>ECEN 4273 Project 2 API documentation</title></head><body>"
        "<h1>ECEN 4273 Project 2: API documentation</h1>"
        f"<p>Generated with pydoc.</p><ul>{links}</ul></body></html>\n"
    )
    written.append(index)
    return written


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate pydoc HTML documentation.")
    parser.add_argument("--out", default="docs/api", help="Output folder (default: docs/api).")
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    import sys
    sys.path.insert(0, str(root))
    for path in generate(Path(args.out).resolve()):
        print(f"Wrote {path}")
