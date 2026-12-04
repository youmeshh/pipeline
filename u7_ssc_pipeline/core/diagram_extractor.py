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
        grid_border_boxes: Optional[List[BoundingBox]] = None,
    ) -> List[Tuple[BoundingBox, bool]]:
        """
        Cluster raw vector drawing paths (`page.get_drawings()`) into bounding boxes
        representing distinct diagrams or matrix grids.
        Clips drawing rects to `[0, page_width] x [0, page_height]` via `PDFLoader.clip_bbox_to_page`,
        preserves horizontal table/matrix grid border strokes (`grid_border_boxes`), and
        excludes standalone KaTeX Bezier `'c'` radical curves and standalone `'re'` fraction bars.
        Returns a list of `(BoundingBox, is_matrix_diagram)`.
        """
        if grid_border_boxes is None:
            from core.math_extractor import MathExtractor

            grid_border_boxes = MathExtractor.detect_grid_border_boxes(
                page_number=page_number,
                drawings=drawings,
                page_width=page_width,
                page_height=page_height,
            )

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
            # Preserve horizontal strokes belonging to a detected matrix/table grid (`Q13`)
            is_grid_stroke = any(
                gb.page_number == page_number
                and abs(clipped.x0 - gb.x0) <= 1.0
                and abs(clipped.y0 - gb.y0) <= 1.0
                and abs(clipped.x1 - gb.x1) <= 1.0
                and abs(clipped.y1 - gb.y1) <= 1.0
                for gb in grid_border_boxes
            )
            # Exclude standalone thin horizontal fraction bars ('re' or single 'l') unless part of a grid
            if not is_grid_stroke and h <= 2.5 and w < 180.0 and ("re" in ops or ops == ["l"]):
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

    def _clamp_diagram_crop_bbox(
        self,
        bbox: BoundingBox,
        is_matrix: bool,
        target_role: str,
        page_width: float = 595.0,
        page_height: float = 842.0,
        avoid_text_boxes: Optional[List[BoundingBox]] = None,
        asset_type: str = "",
    ) -> BoundingBox:
        """
        Compute safe crop bounds around a diagram region, using tight padding for
        matrix grids and embedded rasters while clamping vertically away from text lines (`BUG-P2-02`).
        """
        if is_matrix and target_role == "question":
            x0 = max(0.0, bbox.x0 - 4.0)
            y0 = max(0.0, bbox.y0 - 2.0)
            x1 = min(page_width, bbox.x1 + 4.0)
            y1 = min(page_height, bbox.y1 + 1.5)
        elif asset_type == "embedded_raster":
            x0 = max(0.0, bbox.x0 - 1.5)
            y0 = max(0.0, bbox.y0 - 1.5)
            x1 = min(page_width, bbox.x1 + 1.5)
            y1 = min(page_height, bbox.y1 + 1.5)
        else:
            base = self.pad_option_crop_bbox(
                bbox, page_width=page_width, page_height=page_height
            )
            x0, y0, x1, y1 = base.x0, base.y0, base.x1, base.y1

        for tb in avoid_text_boxes or []:
            if tb.page_number != bbox.page_number:
                continue
            if tb.x1 < bbox.x0 or tb.x0 > bbox.x1:
                continue
            if tb.y1 <= bbox.y0 + 0.5:
                y0 = min(bbox.y0, max(y0, tb.y1 + 1.2))
            elif tb.y0 >= bbox.y1 - 0.5:
                y1 = max(bbox.y1, min(y1, tb.y0 - 1.2))

        return BoundingBox(
            page_number=bbox.page_number,
            x0=x0,
            y0=y0,
            x1=x1,
            y1=y1,
        )

    def link_diagrams_to_question(
        self,
        question_number: int,
        question_bbox: BoundingBox,
        option_bboxes: Dict[str, BoundingBox],
        candidate_regions: List[Tuple[BoundingBox, str, bool]],
        output_dir: Optional[Path] = None,
        pdf_path: Optional[Path] = None,
        avoid_text_boxes: Optional[List[BoundingBox]] = None,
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
            # Determine if this graphic belongs specifically to Option A, B, C, or D.
            # If the graphic sits cleanly above ALL option rows (`reg_bbox.y1 <= min_opt_y0 - 1.5`
            # and `reg_bbox.y0 < min_opt_y0 - 8.0`), it belongs to the question stem (`2019 Statistics`).
            # Otherwise pick the nearest option box by Euclidean center distance.
            min_opt_y0 = min(
                (ob.y0 for ob in option_bboxes.values() if ob.page_number == reg_bbox.page_number),
                default=None,
            )
            sits_strictly_above_options = (
                min_opt_y0 is not None
                and reg_bbox.y1 <= (min_opt_y0 - 1.5)
                and reg_bbox.y0 < (min_opt_y0 - 8.0)
            )
            if not sits_strictly_above_options:
                best_opt_id: Optional[str] = None
                best_dist = float("inf")
                reg_cx = (reg_bbox.x0 + reg_bbox.x1) / 2.0
                reg_cy = (reg_bbox.y0 + reg_bbox.y1) / 2.0
                for opt_id, opt_box in option_bboxes.items():
                    if self._boxes_close_or_overlapping(reg_bbox, opt_box, margin=16.0):
                        opt_cx = (opt_box.x0 + opt_box.x1) / 2.0
                        opt_cy = (opt_box.y0 + opt_box.y1) / 2.0
                        dist = ((reg_cx - opt_cx) ** 2 + (reg_cy - opt_cy) ** 2) ** 0.5
                        if dist < best_dist:
                            best_dist = dist
                            best_opt_id = opt_id
                if best_opt_id is not None:
                    target_role = f"option_{best_opt_id}"

            padded_bbox = self._clamp_diagram_crop_bbox(
                reg_bbox,
                is_matrix=is_matrix,
                target_role=target_role,
                avoid_text_boxes=avoid_text_boxes,
                asset_type=asset_type,
            )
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
