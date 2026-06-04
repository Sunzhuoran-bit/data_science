from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageOps

from nsfc_youth.reference import ReproductionConfig


@dataclass(frozen=True)
class SimilarityResult:
    item: str
    reference_path: Path
    generated_path: Path
    ssim: float
    threshold: float

    @property
    def passed(self) -> bool:
        return self.ssim >= self.threshold


def compare_published_crops(config: ReproductionConfig) -> list[SimilarityResult]:
    results: list[SimilarityResult] = []
    for item in config.crop_items:
        reference = config.work_dir / "reference_crops" / f"{item.name}_reference.png"
        generated = config.output_dir / "figures" / f"{item.name}.png"
        if not reference.exists() or not generated.exists():
            continue
        results.append(
            SimilarityResult(
                item=item.name,
                reference_path=reference,
                generated_path=generated,
                ssim=compute_ssim(reference, generated),
                threshold=config.similarity_threshold,
            )
        )
    return results


def compute_ssim(reference_path: str | Path, generated_path: str | Path) -> float:
    reference = _load_gray(reference_path)
    generated = _load_gray(generated_path).resize(reference.size, Image.Resampling.LANCZOS)
    ref_array = np.asarray(reference, dtype=np.float64)
    gen_array = np.asarray(generated, dtype=np.float64)
    return float(_global_ssim(ref_array, gen_array))


def _global_ssim(x: np.ndarray, y: np.ndarray) -> float:
    c1 = (0.01 * 255) ** 2
    c2 = (0.03 * 255) ** 2
    ux = x.mean()
    uy = y.mean()
    vx = ((x - ux) ** 2).mean()
    vy = ((y - uy) ** 2).mean()
    cov = ((x - ux) * (y - uy)).mean()
    numerator = (2 * ux * uy + c1) * (2 * cov + c2)
    denominator = (ux**2 + uy**2 + c1) * (vx + vy + c2)
    return max(-1.0, min(1.0, numerator / denominator))


def _load_gray(path: str | Path) -> Image.Image:
    with Image.open(path) as image:
        image = ImageOps.exif_transpose(image)
        return ImageOps.grayscale(image.convert("RGB")).copy()


def save_similarity_report(results: list[SimilarityResult], output_dir: str | Path) -> Path:
    reports_dir = Path(output_dir) / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    report = reports_dir / "similarity_report.csv"
    pd.DataFrame(
        [
            {
                "item": result.item,
                "ssim": round(result.ssim, 6),
                "threshold": result.threshold,
                "passed": result.passed,
                "reference_path": str(result.reference_path),
                "generated_path": str(result.generated_path),
            }
            for result in results
        ]
    ).to_csv(report, index=False, encoding="utf-8-sig")
    return report
