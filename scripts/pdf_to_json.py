"""Convert PDFs into searchable paper JSON using the existing project schema."""
import argparse
import json
import re
from pathlib import Path

import pymupdf
import pymupdf4llm
from jsonschema import Draft202012Validator

ROOT = Path(__file__).resolve().parents[1]
RAW, PAPERS = ROOT / "data/raw", ROOT / "data/papers"
CAPTION = re.compile(r"^((?:Table|Figure|Fig\.)\s*(\d+))\s*[:.](?:\s|$)", re.I)
HEADING = re.compile(r"^#{1,6}\s+")
ESTIMATE = re.compile(r"[-+]?\d+(?:\.\d+)?\s*\(\s*\d+(?:\.\d+)?\s*\)[▲•]?")
PIPE = re.compile(r"(?<!\\)\|")


def plain(text):
    return re.sub(r"[*_`]+", "", text).strip()


def read_pages(pdf, pages=None):
    return pymupdf4llm.to_markdown(
        pdf, pages=pages, page_chunks=True, header=False, footer=False, use_ocr=False
    )


def regions(chunk):
    return [(box["class"], pymupdf.Rect(box["bbox"]), chunk["text"][slice(*box["pos"])].strip())
            for box in chunk["page_boxes"]]


def belongs_above(body, caption, max_gap=45):
    overlap = min(body.x1, caption.x1) - max(body.x0, caption.x0)
    return -5 <= caption.y0 - body.y1 <= max_gap and overlap >= .5 * min(body.width, caption.width)


def read_validator(path):
    return Draft202012Validator(json.loads(path.read_text(encoding="utf-8")))


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def repair_numeric_columns(text, page, rect):
    lines = text.splitlines()
    if len(lines) < 3 or not all(line.startswith("|") for line in lines):
        return text
    header = PIPE.split(lines[0][1:-1])
    rows = [PIPE.split(line[1:-1]) for line in lines[2:]]
    estimates = [ESTIMATE.findall("|".join(row[1:])) for row in rows]
    count = len(estimates[0])
    if count <= len(header) - 1 or any(len(row) != count for row in estimates):
        return text
    if any(ESTIMATE.sub("", "|".join(row[1:])).replace("|", "").strip() for row in rows):
        return text
    header_box = pymupdf.Rect(rect.x0 - 2, rect.y0 - 4, rect.x1 + 2, rect.y0 + 10)
    words = page.get_text("words", clip=header_box)
    if not words:
        return text
    first_y = min(word[1] for word in words)
    native = [word[4] for word in sorted(words) if abs(word[1] - first_y) < 3]
    if len(native) != count + 1 or "".join(native) != re.sub(r"\s+", "", "".join(header)):
        return text
    cells = [native, ["---"] * len(native)]
    cells.extend([row[0], *values] for row, values in zip(rows, estimates))
    return "\n".join("|" + "|".join(row) + "|" for row in cells)


def is_section_heading(page, rect):
    for block in page.get_text("dict", clip=rect + (-2, -2, 2, 2))["blocks"]:
        for line in block.get("lines", []):
            for span in line["spans"]:
                if span["text"].strip():
                    return bool(span["flags"] & pymupdf.TEXT_FONT_BOLD)
    return False


def keep_formula_image(page, rect, block, layout, asset_dir):
    # Missing Unicode mappings cannot be inferred from flattened Markdown.
    # Preserve the printed notation by rendering the source region.
    filename = f"math_p{block['page']:03d}_{block['bid']}.png"
    asset_dir.mkdir(parents=True, exist_ok=True)
    page.get_pixmap(clip=rect + (-2, -2, 2, 2), dpi=300, annots=False).save(asset_dir / filename)
    link = f"![Original PDF notation](<{asset_dir.name}/{filename}>)"
    if layout == "formula":
        block["text"] = link
    else:
        text = re.sub(r"\ufffd+", "[symbol in PDF]", block["text"])
        block["text"] = f"{text}\n\n{link}"


def convert(path, paper_id, title=None, *, asset_dir):
    blocks, section = [], "Front matter"
    with pymupdf.open(path) as pdf:
        for number, chunk in enumerate(read_pages(pdf), 1):
            page = pdf[number - 1]
            parts = regions(chunk)
            for index, (layout, rect, text) in enumerate(parts):
                if not text:
                    continue
                match = CAPTION.match(plain(text))
                following = parts[index + 1] if index + 1 < len(parts) else None
                is_figure = following and figure_caption(following[2]) and belongs_above(rect, following[1])
                if match:
                    kind = "caption"
                elif layout == "table" and is_figure:
                    text = page.get_text(clip=rect).strip() or text
                    kind = "text"
                elif layout == "table" and text.startswith("|"):
                    text = repair_numeric_columns(text, page, rect)
                    kind = "table"
                elif layout == "title" or (layout == "section-header" and is_section_heading(page, rect)):
                    kind = "heading"
                    section = plain(HEADING.sub("", text))
                else:
                    kind = "text"
                    if layout == "section-header":
                        text = HEADING.sub("", text)
                if title is None and number == 1 and kind == "heading":
                    title_rect = rect + (-3, -3, 3, 3)
                    title = " ".join(page.get_text(clip=title_rect).split()) or section
                block = dict(bid=f"b{len(blocks) + 1:04d}", page=number,
                             kind=kind, section=section, text=text)
                if match:
                    block["label"] = match[1]
                if "\ufffd" in text:
                    keep_formula_image(page, rect, block, layout, asset_dir)
                blocks.append(block)
    return dict(paper_id=paper_id, title=title or paper_id, blocks=blocks)


def figure_caption(text):
    match = CAPTION.match(plain(text))
    return int(match[2]) if match and match[1].lower().startswith("fig") else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pdf", type=Path)
    parser.add_argument("--paper-id")
    parser.add_argument("--title")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--pdf-dir", type=Path, default=RAW)
    parser.add_argument("--output-dir", type=Path, default=PAPERS)
    parser.add_argument("--schema", type=Path, default=ROOT / "schemas/paper.schema.json")
    args = parser.parse_args()
    if not args.pdf and any((args.paper_id, args.title, args.output)):
        parser.error("--paper-id, --title and --output require --pdf")
    files = [args.pdf] if args.pdf else sorted(args.pdf_dir.glob("*.pdf"))
    if not files:
        parser.error(f"No PDFs in {args.pdf_dir}")
    validator = read_validator(args.schema)
    for path in files:
        paper_id = args.paper_id or path.stem
        output = args.output or args.output_dir / f"{paper_id}.json"
        if output.suffix.lower() != ".json" or output.resolve() in {path.resolve(), args.schema.resolve()}:
            parser.error(f"Invalid JSON output: {output}")
        asset_dir = output.parent / f"{output.stem}_assets"
        paper = convert(path, paper_id, args.title, asset_dir=asset_dir)
        validator.validate(paper)
        print(f"{paper_id}: {len(paper['blocks'])} blocks -> {output}")
        write_json(output, paper)


if __name__ == "__main__":
    main()
