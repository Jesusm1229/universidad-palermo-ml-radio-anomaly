from __future__ import annotations

import shutil
import subprocess
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
PAPER_MD = DOCS / "PAPER.md"
PAPER_HTML = DOCS / "PAPER.html"
PAPER_PDF = DOCS / "PAPER.pdf"


def resolve_tool(name: str) -> str:
    path = shutil.which(name)
    if path:
        return path
    candidate = Path.home() / ".local" / "bin" / name
    if candidate.exists():
        return str(candidate)
    raise FileNotFoundError(f"Required tool not found: {name}")


def main() -> None:
    pandoc = resolve_tool("pandoc")
    wkhtmltopdf = resolve_tool("wkhtmltopdf")

    css = """
    body { font-family: DejaVu Sans, Arial, sans-serif; font-size: 11pt; line-height: 1.45; max-width: 900px; margin: 24px auto; color: #111; }
    h1, h2, h3 { color: #111; }
    table { border-collapse: collapse; width: 100%; margin: 12px 0 18px; font-size: 10pt; }
    th, td { border: 1px solid #ccc; padding: 6px 8px; text-align: left; }
    th { background: #f3f3f3; }
    img { max-width: 100%; height: auto; display: block; margin: 12px auto 18px; }
    code { font-family: DejaVu Sans Mono, monospace; }
    """
    css_path = DOCS / "paper.css"
    css_path.write_text(css, encoding="utf-8")

    subprocess.run(
        [
            pandoc,
            str(PAPER_MD),
            "-f",
            "markdown",
            "-t",
            "html5",
            "--standalone",
            "--css",
            str(css_path),
            "--metadata",
            "title=Deteccion de anomalias en segmentos de senales de radio",
            "-o",
            str(PAPER_HTML),
        ],
        check=True,
        cwd=DOCS,
    )

    subprocess.run(
        [
            wkhtmltopdf,
            "--enable-local-file-access",
            "--page-size",
            "A4",
            "--margin-top",
            "18mm",
            "--margin-bottom",
            "18mm",
            "--margin-left",
            "16mm",
            "--margin-right",
            "16mm",
            str(PAPER_HTML),
            str(PAPER_PDF),
        ],
        check=True,
        cwd=DOCS,
    )

    print(f"Wrote {PAPER_PDF}")


if __name__ == "__main__":
    main()
