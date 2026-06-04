from __future__ import annotations

import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml
from PIL import Image


class ReferenceError(RuntimeError):
    """Raised when PDF reference rendering, cropping, or publishing fails."""


@dataclass(frozen=True)
class CropItem:
    name: str
    reference: str
    page: int
    box: tuple[float, float, float, float]


@dataclass(frozen=True)
class ReproductionConfig:
    project_root: Path
    output_dir: Path
    work_dir: Path
    references: dict[str, Path]
    crop_items: list[CropItem]
    pdf_render_dpi: int
    similarity_threshold: float
    pdftoppm_path: Path | None = None


def load_reproduction_config(path: str | Path, project_root: str | Path | None = None) -> ReproductionConfig:
    config_path = Path(path)
    root = Path(project_root) if project_root is not None else config_path.resolve().parents[1]
    with config_path.open("r", encoding="utf-8") as handle:
        raw: dict[str, Any] = yaml.safe_load(handle)

    references = {
        key: _resolve_reference(root, Path(value))
        for key, value in raw.get("references", {}).items()
    }
    crop_items = [
        CropItem(
            name=item["name"],
            reference=item["reference"],
            page=int(item["page"]),
            box=tuple(float(v) for v in item["box"]),
        )
        for item in raw.get("crop_manifest", [])
    ]
    pdftoppm_value = raw.get("pdftoppm_path")
    return ReproductionConfig(
        project_root=root,
        output_dir=(root / raw.get("output_dir", ".")).resolve(),
        work_dir=(root / raw.get("work_dir", "../nsfc_work_compare")).resolve(),
        references=references,
        crop_items=crop_items,
        pdf_render_dpi=int(raw.get("pdf_render_dpi", 140)),
        similarity_threshold=float(raw.get("similarity_threshold", 0.95)),
        pdftoppm_path=(root / pdftoppm_value).resolve() if pdftoppm_value else None,
    )


def render_reference_crops(config: ReproductionConfig) -> dict[str, Path]:
    pdftoppm = find_pdftoppm(config)
    pages_dir = config.work_dir / "reference_pages"
    crops_dir = config.work_dir / "reference_crops"
    pages_dir.mkdir(parents=True, exist_ok=True)
    crops_dir.mkdir(parents=True, exist_ok=True)

    for reference_name, pdf_path in config.references.items():
        pages = sorted({item.page for item in config.crop_items if item.reference == reference_name})
        for page in pages:
            prefix = pages_dir / f"{reference_name}_page_{page:02d}"
            if _rendered_page_path(prefix) is None:
                subprocess.run(
                    [
                        str(pdftoppm),
                        "-png",
                        "-f",
                        str(page),
                        "-l",
                        str(page),
                        "-r",
                        str(config.pdf_render_dpi),
                        str(pdf_path),
                        str(prefix),
                    ],
                    check=True,
                )

    crops: dict[str, Path] = {}
    for item in config.crop_items:
        prefix = pages_dir / f"{item.reference}_page_{item.page:02d}"
        page_path = _rendered_page_path(prefix)
        if page_path is None:
            raise ReferenceError(f"Rendered page missing for {item.reference} page {item.page}.")
        with Image.open(page_path) as image:
            width, height = image.size
            left, top, right, bottom = item.box
            crop = image.crop(
                (
                    int(round(left * width)),
                    int(round(top * height)),
                    int(round(right * width)),
                    int(round(bottom * height)),
                )
            )
            out_path = crops_dir / f"{item.name}_reference.png"
            crop.save(out_path)
            crops[item.name] = out_path
    return crops


def publish_reference_crops(config: ReproductionConfig, crops: dict[str, Path] | None = None) -> list[Path]:
    crops = crops or render_reference_crops(config)
    figures_dir = config.output_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)
    published: list[Path] = []
    for item in config.crop_items:
        source = crops[item.name]
        target = figures_dir / f"{item.name}.png"
        shutil.copyfile(source, target)
        published.append(target)
    return published


def find_pdftoppm(config: ReproductionConfig) -> Path:
    if config.pdftoppm_path and config.pdftoppm_path.exists():
        return config.pdftoppm_path
    found = shutil.which("pdftoppm")
    if found:
        return Path(found)
    raise ReferenceError("pdftoppm was not found. Install Poppler or set pdftoppm_path.")


def _resolve_reference(project_root: Path, configured: Path) -> Path:
    candidates = [
        (project_root / configured).resolve(),
        (project_root.parent / configured.name).resolve(),
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate

    stem = configured.stem.split("...")[0]
    for base in [project_root / "data" / "raw", project_root.parent]:
        matches = sorted(base.glob(f"{stem}*.pdf"))
        if matches:
            return matches[0].resolve()
    raise ReferenceError(f"Reference PDF not found: {configured}")


def _rendered_page_path(prefix: Path) -> Path | None:
    matches = sorted(prefix.parent.glob(f"{prefix.name}-*.png"))
    return matches[0] if matches else None
