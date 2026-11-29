"""Convert PDFs into searchable paper JSON using the existing project schema."""
import argparse
import json
import re
from bisect import bisect_right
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
BENCHMARK_NUMBER = re.compile(r"[+-]?\d+(?:\.\d+)?")
IR_INTERVAL = re.compile(r"IR\s*∈\s*\[\s*(\d+)\s*,\s*(\d+)\s*\)")
DATASET_COUNT = re.compile(r"\(\d+ datasets\)")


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


def wide_benchmark_table(page, rect):
    """Recover wide numeric tables whose Markdown merges adjacent methods."""
    clip = rect + (-2, -2, 2, 2)
    words = page.get_text("words", clip=clip)

    # RUS, CC and IHT identify the method header independently of the
    # paper ID, table number and order of the remaining methods.
    for rus in (word for word in words if word[4] == "RUS"):
        header = sorted(word for word in words
                        if word[0] >= rus[0] and abs(word[1] - rus[1]) < 0.75)
        if [word[4] for word in header[:3]] == ["RUS", "CC", "IHT"]:
            break
    else:
        return None
    base = next((word for word in words if word[4] == "Base" and word[2] < rus[0]
                 and 0 <= rus[1] - word[1] < 8), None)
    if base is None:
        return None

    methods = ["Base", *(word[4] for word in header)]
    if len(methods) < 20 or len(methods) != len(set(methods)):
        return None
    centers = [(word[0] + word[2]) / 2 for word in [base, *header]]
    limits = [(left + right) / 2 for left, right in zip(centers, centers[1:])]
    data = []
    for word in sorted(words, key=lambda word: word[1]):
        if word[1] < rus[3]:
            continue
        if not data or abs(word[1] - data[-1][0][1]) >= 0.75:
            data.append([])
        data[-1].append(word)

    summary = any(word[4] == "Metric" and word[2] < base[0]
                  and abs(word[1] - base[1]) < 0.75 for word in words)
    rows = []
    for line in data:
        values = sorted(word for word in line if word[0] >= base[0] - 2)
        if not any(BENCHMARK_NUMBER.fullmatch(word[4]) for word in values):
            continue
        if (len(values) != len(methods)
                or any(not BENCHMARK_NUMBER.fullmatch(word[4]) for word in values)
                or any(bisect_right(limits, (word[0] + word[2]) / 2) != index
                       for index, word in enumerate(values))):
            return None
        labels = [word[4] for word in sorted(line) if word[2] < base[0] - 2]
        if not labels:
            return None
        label = labels[-1] if summary else " ".join(labels)
        rows.append([label, *(word[4] for word in values)])

    if not rows:
        return None
    if not summary:
        if not any(word[4] == "Dataset" and word[2] < base[0]
                   and abs(word[1] - base[1]) < 0.75 for word in words):
            return None
        return markdown_table(["Dataset", *methods], rows)

    # CLIMB prints the interval labels vertically across the score and
    # rank rows. Read them from the PDF text rather than the Markdown cells.
    groups, counts = [], []
    for block in page.get_text("dict", clip=clip)["blocks"]:
        for line in block.get("lines", []):
            if abs(line["dir"][0]) > 0.1:
                continue
            label = " ".join("".join(span["text"] for span in line["spans"]).split())
            _, top, _, bottom = line["bbox"]
            center = (top + bottom) / 2
            if interval := IR_INTERVAL.fullmatch(label):
                groups.append((center, f"IR ∈ [{interval[1]}, {interval[2]})"))
            elif DATASET_COUNT.fullmatch(label):
                counts.append((center, label))
    metrics = ["AP", "F1", "BAC"]
    if (not groups or len(groups) != len(counts)
            or [row[0] for row in rows] != metrics * 2 * len(groups)):
        return None

    labeled = []
    for index, ((group_y, group), (count_y, count)) in enumerate(zip(sorted(groups), sorted(counts))):
        if abs(group_y - count_y) > 3:
            return None
        for stat, offset in (("Score", 0), ("Rank", len(metrics))):
            start = index * 2 * len(metrics) + offset
            labeled.extend([f"{group} {count}", stat, *row] for row in rows[start:start + len(metrics)])
    return markdown_table(["Dataset group", "Statistic", "Metric", *methods], labeled)


def markdown_table(header, rows):
    return "\n".join("|" + "|".join(row) + "|" for row in [header, ["---"] * len(header), *rows])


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
                    text = wide_benchmark_table(page, rect) or repair_numeric_columns(text, page, rect)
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
