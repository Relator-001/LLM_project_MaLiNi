"""Render figures from PDFs and add relative PNG links to their JSON captions."""
import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

import pymupdf

from pdf_to_json import PAPERS, RAW, ROOT, belongs_above, figure_caption, read_pages, read_validator, regions, write_json

LINK = re.compile(r"\n<!-- figure-asset:start -->.*?<!-- figure-asset:end -->", re.S)


def crop_box(page, parts, number):
    captions = [i for i, (_, _, text) in enumerate(parts) if figure_caption(text) == number]
    if len(captions) != 1 or captions[0] == 0:
        raise ValueError("expected a single caption after a figure region")
    index = captions[0]
    _, caption, _ = parts[index]
    kind, body, _ = parts[index - 1]
    if kind not in {"picture", "table", "text"} or not belongs_above(body, caption):
        raise ValueError("no matching region above the caption")

    # Picture regions come from the layout engine. A text or table region
    # must also have native drawing geometry, e.g. a diagram or a framed prompt.
    padding = 4 if kind == "picture" else 16
    search = pymupdf.Rect(body.x0-padding, body.y0-padding, body.x1+padding, body.y1+padding)
    search.y1 = min(search.y1, caption.y0 - 2)
    search &= page.rect
    if kind == "picture":
        return search

    clusters = page.cluster_drawings(clip=search, x_tolerance=8, y_tolerance=8)
    frame = pymupdf.Rect()
    for box in clusters:
        if box.intersects(body) and max(box.width, box.height) >= 10:
            frame |= box
    if frame.is_empty or (frame & body).get_area() < .5 * body.get_area():
        raise ValueError("no drawing matching the region")
    return (pymupdf.Rect(frame.x0-2, frame.y0-2, frame.x1+2, frame.y1+2) & search)


def export(pdf_path, input_path, output_path, validator):
    paper = json.loads(input_path.read_text(encoding="utf-8"))
    validator.validate(paper)
    by_page = defaultdict(list)
    for block in paper["blocks"]:
        if block["kind"] == "caption" and (number := figure_caption(block["text"])):
            by_page[block["page"] - 1].append((number, block))
    if not by_page:
        raise ValueError("no figure captions found")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    assets = output_path.parent / f"{output_path.stem}_assets"
    assets.mkdir(exist_ok=True)

    pages = sorted(by_page)
    count = 0
    with pymupdf.open(pdf_path) as pdf:
        if pages[0] < 0 or pages[-1] >= len(pdf):
            raise ValueError("caption page is outside the PDF")
        chunks = read_pages(pdf, pages)
        for index, chunk in zip(pages, chunks, strict=True):
            page = pdf[index]
            parts = regions(chunk)
            for number, block in by_page[index]:
                try:
                    crop = crop_box(page, parts, number)
                except ValueError as error:
                    raise ValueError(f"page {index+1}, Figure {number}: {error}") from error
                image = assets / f"figure_{number:03d}_p{index+1:03d}.png"
                page.get_pixmap(clip=crop, dpi=300, alpha=False, annots=False).save(image)
                relative = image.relative_to(output_path.parent).as_posix()
                block["text"] = LINK.sub("", block["text"]) + (
                    f"\n<!-- figure-asset:start -->\n![Figure {number}](<{relative}>)\n<!-- figure-asset:end -->"
                )
                count += 1
    validator.validate(paper)
    write_json(output_path, paper)
    return count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pdf", type=Path)
    parser.add_argument("--paper", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--pdf-dir", type=Path, default=RAW)
    parser.add_argument("--paper-dir", type=Path, default=PAPERS)
    parser.add_argument("--schema", type=Path, default=ROOT / "schemas/paper.schema.json")
    args = parser.parse_args()
    if any((args.pdf, args.paper, args.output)) and not all((args.pdf, args.paper, args.output)):
        parser.error("use --pdf, --paper and --output together")
    files = [args.pdf] if args.pdf else sorted(args.pdf_dir.glob("*.pdf"))
    if not files:
        parser.error(f"No PDFs in {args.pdf_dir}")
    validator = read_validator(args.schema)
    failed = False
    for pdf in files:
        source = args.paper or args.paper_dir / f"{pdf.stem}.json"
        output = args.output or source
        if output.suffix.lower() != ".json" or output.resolve() == args.schema.resolve():
            parser.error(f"Invalid JSON output: {output}")
        try:
            count = export(pdf, source, output, validator)
        except ValueError as error:
            print(f"{pdf.stem}: {error}")
            failed = True
        else:
            print(f"{pdf.stem}: {count} figures -> {output}")
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
