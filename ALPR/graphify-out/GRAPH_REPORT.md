# Graph Report - ALPR  (2026-12-14)

## Corpus Check
- 24 files · ~14,547 words
- Verdict: corpus is large enough that graph structure adds value.
- Unclassified: 1 file(s) not represented in the graph (top: .pt 1)

## Summary
- 265 nodes · 737 edges · 10 communities (8 shown, 2 thin omitted)
- Extraction: 94% EXTRACTED · 6% INFERRED · 0% AMBIGUOUS · INFERRED: 43 edges (avg confidence: 0.92)
- Token cost: 0 input · 0 output

## Graph Freshness
- Built from commit: `9b10d0d4`
- Run `git rev-parse HEAD` and compare to check if the graph is stale.
- Run `graphify update .` after code changes (no API cost).

## Community Hubs (Navigation)
- app.py
- Detection
- test_plate_templates.py
- ImageProcessor
- LicensePlateDetector
- EasyOCRReader
- numpy
- ImageProcessor
- interface.py

## God Nodes (most connected - your core abstractions)
1. `main()` - 29 edges
2. `Detection` - 26 edges
3. `rectify_plate()` - 25 edges
4. `RecognitionService` - 25 edges
5. `ImageProcessor` - 24 edges
6. `PreprocessConfig` - 22 edges
7. `OCRConfig` - 22 edges
8. `EasyOCRReader` - 20 edges
9. `RectificationConfig` - 17 edges
10. `OCRDetail` - 15 edges

## Surprising Connections (you probably didn't know these)
- `test_detection_rejects_invalid_coordinates()` --calls--> `Detection`  [EXTRACTED]
  tests/test_detector.py → src/models/schemas.py
- `load_service()` --calls--> `RecognitionService`  [EXTRACTED]
  app.py → src/services/recognition_service.py
- `_render_stage1_controls()` --calls--> `DetectorConfig`  [EXTRACTED]
  app.py → src/models/schemas.py
- `_render_stage2_controls()` --calls--> `PreprocessConfig`  [EXTRACTED]
  app.py → src/models/schemas.py
- `_render_stage3_controls()` --calls--> `OCRConfig`  [EXTRACTED]
  app.py → src/models/schemas.py

## Import Cycles
- None detected.

## Communities (10 total, 2 thin omitted)

### Community 0 - "app.py"
Cohesion: 0.09
Nodes (20): _apply_preset_to_state(), _init_session_defaults(), _load_input_image(), load_service(), main(), _render_stage1_controls(), _render_stage2_controls(), _render_stage3_controls() (+12 more)

### Community 1 - "Detection"
Cohesion: 0.11
Nodes (14): Detection, DetectorConfig, OCRConfig, OCRDetail, PipelineTrace, PlatePipelineTrace, RecognitionResult, RecognitionService (+6 more)

### Community 2 - "test_plate_templates.py"
Cohesion: 0.11
Nodes (19): BorderInspection, detect_separators(), extract_regions(), inspect_border(), PlateTemplateOCR, PlateTemplateOCRResult, RegionOCR, segment_single_row_regions() (+11 more)

### Community 3 - "ImageProcessor"
Cohesion: 0.13
Nodes (13): compute_image_metrics(), _ensure_odd(), ImageProcessor, _to_gray(), segment_plate_characters(), PreprocessConfig, PreprocessStep, test_crop_accepts_shared_detection() (+5 more)

### Community 4 - "LicensePlateDetector"
Cohesion: 0.08
Nodes (6): detect_plates(), LicensePlateDetector, test_application_imports_and_has_streamlit_entry_point(), test_detection_rejects_invalid_coordinates(), test_detector_rejects_bad_images(), test_detector_returns_detection_objects_and_clips_boxes()

### Community 5 - "EasyOCRReader"
Cohesion: 0.12
Nodes (10): OCRReader, apply_vn_plate_confusion_fix(), EasyOCRReader, OCRBoxResult, Reader, test_ocr_detailed_keeps_format_and_fixes_vn_confusions(), test_ocr_fixes_z_and_2_by_position(), test_ocr_normalizes_and_orders_text() (+2 more)

### Community 6 - "numpy"
Cohesion: 0.26
Nodes (18): _candidate_quality(), _find_quadrilaterals(), _gray(), _order_corners(), RectificationConfig, RectificationResult, rectify_plate(), test_border_detection_crops_confident_dark_frame_and_respects_no_border() (+10 more)

### Community 8 - "interface.py"
Cohesion: 0.60
Nodes (3): detect_plates(), Detection, Image

## Knowledge Gaps
- **2 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `Detection` connect `Detection` to `app.py`, `ImageProcessor`, `LicensePlateDetector`?**
  _High betweenness centrality (0.112) - this node is a cross-community bridge._
- **Are the 5 inferred relationships involving `Detection` (e.g. with `detect_plates()` and `LicensePlateDetector`) actually correct?**
  _`Detection` has 5 INFERRED edges - model-reasoned connections that need verification._
- **Should `app.py` be split into smaller, more focused modules?**
  _Cohesion score 0.09393939393939393 - nodes in this community are weakly interconnected._
- **Why does `main()` connect `app.py` to `Detection`, `test_plate_templates.py`, `ImageProcessor`, `EasyOCRReader`, `numpy`?**
  _High betweenness centrality (0.065) - this node is a cross-community bridge._
- **Should `Detection` be split into smaller, more focused modules?**
  _Cohesion score 0.1109936575052854 - nodes in this community are weakly interconnected._
- **Why does `RecognitionService` connect `Detection` to `app.py`, `ImageProcessor`, `LicensePlateDetector`, `EasyOCRReader`, `numpy`?**
  _High betweenness centrality (0.061) - this node is a cross-community bridge._
- **Should `test_plate_templates.py` be split into smaller, more focused modules?**
  _Cohesion score 0.1076923076923077 - nodes in this community are weakly interconnected._