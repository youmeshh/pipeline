"""
Diagram, Matrix & Embedded Image Extractor (`core/diagram_extractor.py`)
Addresses the known 01 Oct 2026 Tier-1 Shift 1 regression issues:
- "Matrix diagram"
- "Option crops"

Rules enforced:
- Extract original embedded images.
- Detect vector graphics (including matrix grids, Venn diagrams, geometric figures).
- Render relevant page regions when necessary with padding so option crops are never truncated.
- Preserve original visual content and SHA-256 hash.
- Maintain strict question-to-diagram and option-to-diagram coordinate mapping.
- NEVER generate synthetic replacement diagrams.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, Dict, List, Optional

from config import PipelineConfig
from core.pdf_loader import PDFLoader
from models.extracted_question import BoundingBox, DiagramAsset


class DiagramExtractor:
    """
    Detects and extracts embedded raster figures and vector drawing clusters
    (such as Reasoning Matrix diagrams, figure series, paper folding, and Quant geometry)
    and maps each visual asset to its exact question or option bounding box.
    """

    def __init__(
        self,
        config: Optional[PipelineConfig] = None,
        loader: Optional[PDFLoader] = None,
    ) -> None:
        self.config = config or PipelineConfig()
        self.loader = loader or PDFLoader(self.config)

    def cluster_vector_drawings(
        self,
        page_number: int,
        drawings: List[Dict[str, Any]],
        merge_margin_pt: float = 12.0,
        min_dimension_pt: float = 24.0,
        page_width: float = 595.9,
        page_height: float = 842.0,
    ) -> List[Tuple[BoundingBox, bool]]:
        """
        Cluster raw vector drawing paths (`page.get_drawings()`) into bounding boxes
        representing distinct diagrams or matrix grids.
        Clips drawing rects to `[0, page_width] x [0, page_height]` via `PDFLoader.clip_bbox_to_page`
        and excludes standalone KaTeX Bezier `'c'` radical curves and thin `'re'` fraction bars.
        Returns a list of `(BoundingBox, is_matrix_diagram)`.
        """
        raw_boxes: List[BoundingBox] = []
        for d in drawings:
            rect = d.get("rect")
            if not rect or len(rect) != 4:
                continue
            clipped = PDFLoader.clip_bbox_to_page(
                rect, page_width=page_width, page_height=page_height, page_number=page_number
            )
            if clipped is None:
                continue
            w = clipped.width
            h = clipped.height
            # Ignore full-page border frames or tiny 1pt artifacts
            if w > 520 and h > 700:
                continue
            if w < 1.5 and h < 1.5:
                continue

            items = d.get("items") or []
            ops = [itm[0] for itm in items if isinstance(itm, (list, tuple)) and len(itm) >= 1]
            # Exclude standalone thin horizontal fraction bars ('re' or single 'l')
            if h <= 2.5 and w < 180.0 and ("re" in ops or ops == ["l"]):
                continue
            # Exclude standalone KaTeX Bezier radical glyphs ('c' curves with height 5..45pt)
            if "c" in ops and 5.0 <= h <= 45.0 and not (w >= 80.0 and h >= 50.0):
                continue

            raw_boxes.append(clipped)

        if not raw_boxes:
            return []

        # Iteratively merge overlapping or adjacent vector bounding boxes
        clusters = list(raw_boxes)
        changed = True
        while changed:
            changed = False
            next_clusters: List[BoundingBox] = []
            used = [False] * len(clusters)
            for i in range(len(clusters)):
                if used[i]:
                    continue
                curr = clusters[i]
                for j in range(i + 1, len(clusters)):
                    if used[j]:
                        continue
                    other = clusters[j]
                    if self._boxes_close_or_overlapping(curr, other, merge_margin_pt):
                        curr = BoundingBox(
                            page_number=page_number,
                            x0=min(curr.x0, other.x0),
                            y0=min(curr.y0, other.y0),
                            x1=max(curr.x1, other.x1),
                            y1=max(curr.y1, other.y1),
                        )
                        used[j] = True
                        changed = True
                next_clusters.append(curr)
            clusters = next_clusters

        result: List[Tuple[BoundingBox, bool]] = []
        for cluster in clusters:
            if cluster.width >= min_dimension_pt and cluster.height >= min_dimension_pt:
                # Count how many raw drawing segments fell inside this cluster (high count => matrix/grid)
                member_count = sum(
                    1
                    for rb in raw_boxes
                    if self._boxes_close_or_overlapping(cluster, rb, 2.0)
                )
                is_matrix = member_count >= 16 and 0.45 <= (cluster.width / max(1.0, cluster.height)) <= 2.4
                result.append((cluster, is_matrix))

        return result

    def pad_option_crop_bbox(
        self,
        bbox: BoundingBox,
        page_width: float = 595.0,
        page_height: float = 842.0,
        pad_pt: float = 6.0,
    ) -> BoundingBox:
        """
        Add safety padding around option diagram crops so outer strokes, arrows,
        or matrix labels are never clipped (fixes the 01 Oct 2026 option-crop regression).
        """
        return BoundingBox(
            page_number=bbox.page_number,
            x0=max(0.0, bbox.x0 - pad_pt),
            y0=max(0.0, bbox.y0 - pad_pt),
            x1=min(page_width, bbox.x1 + pad_pt),
            y1=min(page_height, bbox.y1 + pad_pt),
        )

    def link_diagrams_to_question(
        self,
        question_number: int,
        question_bbox: BoundingBox,
        option_bboxes: Dict[str, BoundingBox],
        candidate_regions: List[Tuple[BoundingBox, str, bool]],
        output_dir: Optional[Path] = None,
        pdf_path: Optional[Path] = None,
    ) -> List[DiagramAsset]:
        """
        Associate candidate image/vector regions `(bbox, asset_type, is_matrix)` on the page
        with a specific question or its options (A, B, C, D) based on vertical and horizontal
        containment.
        """
        assets: List[DiagramAsset] = []
        q_y_min = question_bbox.y0 - 10.0
        q_y_max = question_bbox.y1 + 25.0
        if option_bboxes:
            q_y_max = max(q_y_max, max(ob.y1 for ob in option_bboxes.values()) + 20.0)

        idx = 0
        for reg_bbox, asset_type, is_matrix in candidate_regions:
            if reg_bbox.page_number != question_bbox.page_number:
                continue
            mid_y = (reg_bbox.y0 + reg_bbox.y1) / 2.0
            if not (q_y_min <= mid_y <= q_y_max):
                continue

            idx += 1
            target_role = "question"
            # Determine if this graphic belongs specifically to Option A, B, C, or D
            for opt_id, opt_box in option_bboxes.items():
                if self._boxes_close_or_overlapping(reg_bbox, opt_box, margin=14.0):
                    target_role = f"option_{opt_id}"
                    break

            padded_bbox = self.pad_option_crop_bbox(reg_bbox)
            asset_id = f"Q{question_number:03d}_P{reg_bbox.page_number:02d}_{target_role}_{idx}"
            saved_path: Optional[str] = None
            sha256_digest: Optional[str] = None

            crop_dpi = getattr(self.config.resources, "high_res_crop_dpi", 300) or 300
            if pdf_path is not None and output_dir is not None and pdf_path.exists():
                output_dir.mkdir(parents=True, exist_ok=True)
                png_bytes = self.loader.render_page_region_png_bytes(
                    pdf_path, reg_bbox.page_number, bbox=padded_bbox, dpi=crop_dpi
                )
                sha256_digest = hashlib.sha256(png_bytes).hexdigest()
                out_file = output_dir / f"{asset_id}.png"
                out_file.write_bytes(png_bytes)
                saved_path = str(out_file)

            assets.append(
                DiagramAsset(
                    asset_id=asset_id,
                    question_number=question_number,
                    page_number=reg_bbox.page_number,
                    bbox=padded_bbox,
                    asset_type=asset_type,
                    file_path=saved_path,
                    sha256_hash=sha256_digest,
                    width_px=int(padded_bbox.width * (crop_dpi / 72.0)),
                    height_px=int(padded_bbox.height * (crop_dpi / 72.0)),
                    target_role=target_role,
                    is_matrix_diagram=is_matrix,
                )
            )
        return assets

    @staticmethod
    def _boxes_close_or_overlapping(
        a: BoundingBox, b: BoundingBox, margin: float = 8.0
    ) -> bool:
        if a.page_number != b.page_number:
            return False
        return not (
            (a.x1 + margin) < b.x0
            or (b.x1 + margin) < a.x0
            or (a.y1 + margin) < b.y0
            or (b.y1 + margin) < a.y0
        )
