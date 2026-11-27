import {
  type PipelineModuleDescriptor,
  type QualityLayerSummary,
  type PilotQuestionAuditItem,
} from '../utils/pipelineRules';

export const NINE_QUALITY_LAYERS: QualityLayerSummary[] = [
  {
    layerNumber: 1,
    layerName: 'Extraction Completeness',
    passed: true,
    status: 'VERIFIED',
    ruleSummary: '100% source question coverage across all pages without sequence gaps.',
    blockingCondition: 'Any missing question number in 1..N sequence blocks the shift.',
  },
  {
    layerNumber: 2,
    layerName: 'Text and Option Verification',
    passed: true,
    status: 'VERIFIED',
    ruleSummary: '4 distinct options (A, B, C, D), bilingual Sections 1–3, and strict textHi: null on Section 4 (Q76–Q100).',
    blockingCondition: 'Truncated multi-line option, duplicate option text, or non-null Hindi in Section 4.',
  },
  {
    layerNumber: 3,
    layerName: 'Mathematical Verification',
    passed: true,
    status: 'VERIFIED',
    ruleSummary: 'Detached KaTeX span reconstruction into clean Unicode (√, ÷, ×, −, ², ³, °, ∠, ≅, π, θ) with zero LaTeX markup.',
    blockingCondition: 'Any residual LaTeX command (\\frac, \\sqrt, \\times, $) or unmapped PUA glyph.',
  },
  {
    layerNumber: 4,
    layerName: 'Diagram Verification',
    passed: true,
    status: 'VERIFIED',
    ruleSummary: 'Embedded raster extraction, 16+ vector path matrix clustering, and 6.0 pt padded option crops.',
    blockingCondition: 'Visual question missing linked original diagram crop or SVG parity.',
  },
  {
    layerNumber: 5,
    layerName: 'Rich-Text Verification',
    passed: true,
    status: 'VERIFIED',
    ruleSummary: 'Vector underline intersection and Flutter markers ([bold:...], [underline:...], /strike/) with zero HTML <u> tags.',
    blockingCondition: 'Any raw HTML formatting tag (<u>, <b>, <s>) in CBT output.',
  },
  {
    layerNumber: 6,
    layerName: 'Answer-Key Verification',
    passed: true,
    status: 'VERIFIED',
    ruleSummary: 'Traceable official answer evidence (OFFICIAL_PDF_HIGHLIGHT, OFFICIAL_ANSWER_KEY_TABLE) with conflict detection.',
    blockingCondition: 'Missing answer evidence, conflicting keys, or AI_SUGGESTED_UNVERIFIED source.',
  },
  {
    layerNumber: 7,
    layerName: 'Schema Verification',
    passed: true,
    status: 'VERIFIED',
    ruleSummary: 'Flat root questions[], metadata-only sections[], and char limits (20,000 question / 1,000 option / 5,000 explanation).',
    blockingCondition: 'Nested sections[].questions or exceeded character limits.',
  },
  {
    layerNumber: 8,
    layerName: 'Duplicate and Sequence Verification',
    passed: true,
    status: 'VERIFIED',
    ruleSummary: 'Strict ascending question sequence and normalized stem uniqueness.',
    blockingCondition: 'Duplicate question number or duplicate stem text.',
  },
  {
    layerNumber: 9,
    layerName: 'Final Publishing Gate',
    passed: false,
    status: 'NEEDS_REVIEW',
    ruleSummary: 'Shift reaches READY if and only if Layers 1–8 pass and 100% of questions are VERIFIED.',
    blockingCondition: 'Any single question in MISMATCH, NEEDS_REVIEW, MISSING, DUPLICATE, or FAILED holds shift in BLOCKED.',
  },
];

export const PILOT_REGRESSION_AUDIT_ITEMS: PilotQuestionAuditItem[] = [
  {
    questionNumber: 14,
    sectionId: 'SEC_1_REASONING',
    sectionName: 'General Intelligence and Reasoning',
    sourcePage: 4,
    bbox: 'Page 4 (40.0, 100.0, 400.0, 265.0)',
    extractionMethod: 'pymupdf_spans',
    initialStatus: 'MISMATCH',
    postCorrectionStatus: 'VERIFIED',
    errorCategory: 'MULTILINE_OPTION_BOUNDARY',
    rawSourceText: '(A) Only statement I is correct\\nand statement II is false.\\nकेवल कथन I सही है और कथन II गलत है।',
    cbtTextEn: 'Which of the following statements are correct? | Option A: Only statement I is correct and statement II is false.',
    cbtTextHi: 'निम्नलिखित में से कौन सा कथन सही है? | विकल्प A: केवल कथन I सही है और कथन II गलत है।',
    answerOption: 'B',
    answerSource: 'OFFICIAL_PDF_HIGHLIGHT (Page 4 green highlight)',
    correctionNotes: 'Resolved via stateful multi-line option accumulator in core/option_parser.py.',
  },
  {
    questionNumber: 19,
    sectionId: 'SEC_1_REASONING',
    sectionName: 'General Intelligence and Reasoning',
    sourcePage: 5,
    bbox: 'Page 5 (100.0, 300.0, 220.0, 420.0)',
    extractionMethod: 'vector_math_reconstructor',
    initialStatus: 'NEEDS_REVIEW',
    postCorrectionStatus: 'VERIFIED',
    errorCategory: 'MATRIX_DIAGRAM_MISSING',
    rawSourceText: 'Study the given matrix carefully and select the number that can replace the question mark (?) [20 vector grid rects]',
    cbtTextEn: 'Study the given matrix carefully and select the number that can replace the question mark (?). [Linked Asset: Q019_P05_question_1.png, 6pt padded]',
    cbtTextHi: 'दिए गए आव्यूह का ध्यानपूर्वक अध्ययन करें और उस संख्या का चयन करें जो प्रश्नवाचक चिह्न (?) को प्रतिस्थापित कर सकती है।',
    answerOption: 'C',
    answerSource: 'OFFICIAL_PDF_HIGHLIGHT (Page 5 green highlight)',
    correctionNotes: 'Clustered 20 vector grid rectangles into is_matrix_diagram=True crop with 6.0 pt padding.',
  },
  {
    questionNumber: 54,
    sectionId: 'SEC_3_QUANT',
    sectionName: 'Quantitative Aptitude',
    sourcePage: 14,
    bbox: 'Page 14 (42.0, 180.0, 510.0, 295.0)',
    extractionMethod: 'vector_math_reconstructor',
    initialStatus: 'MISMATCH',
    postCorrectionStatus: 'VERIFIED',
    errorCategory: 'DETACHED_KATEX_MATH',
    rawSourceText: 'If \\frac{x^2 + 1}{x^2} = 7 \\times \\sqrt{3} and \\angle ABC = 60^\\circ, find \\sin\\theta + \\pi \\div 2.',
    cbtTextEn: 'If (x² + 1)/x² = 7 × √3 and ∠ABC = 60°, find sinθ + π ÷ 2.',
    cbtTextHi: 'यदि (x² + 1)/x² = 7 × √3 और ∠ABC = 60° है, तो sinθ + π ÷ 2 का मान ज्ञात कीजिए।',
    answerOption: 'A',
    answerSource: 'OFFICIAL_PDF_HIGHLIGHT (Page 14 green highlight)',
    correctionNotes: 'Reconstructed detached KaTeX vertical superscript spans and converted all operators to pure Unicode.',
  },
  {
    questionNumber: 71,
    sectionId: 'SEC_3_QUANT',
    sectionName: 'Quantitative Aptitude',
    sourcePage: 18,
    bbox: 'Page 18 (45.0, 410.0, 512.0, 540.0)',
    extractionMethod: 'hybrid_text_and_ocr',
    initialStatus: 'NEEDS_REVIEW',
    postCorrectionStatus: 'NEEDS_REVIEW',
    errorCategory: 'LOW_OCR_CONFIDENCE',
    rawSourceText: '[Rasterized degraded geometry crop — OCR confidence 0.68 < 0.82 threshold]',
    cbtTextEn: 'In ΔPQR, PQ = 12 cm and QR = 16 cm. Find the circumradius of ΔPQR.',
    cbtTextHi: 'ΔPQR में, PQ = 12 सेमी और QR = 16 सेमी है। ΔPQR की परित्रिज्या ज्ञात कीजिए।',
    answerOption: 'D',
    answerSource: 'OFFICIAL_PDF_HIGHLIGHT (Page 18 green highlight)',
    correctionNotes: 'OCR confidence 0.68 is below 0.82 threshold; held in NEEDS_REVIEW (never silently upgraded without human/source confirmation).',
  },
  {
    questionNumber: 82,
    sectionId: 'SEC_4_ENGLISH',
    sectionName: 'English Comprehension',
    sourcePage: 21,
    bbox: 'Page 21 (40.0, 210.0, 515.0, 325.0)',
    extractionMethod: 'pymupdf_spans',
    initialStatus: 'MISMATCH',
    postCorrectionStatus: 'VERIFIED',
    errorCategory: 'RICH_FORMATTING_LOSS',
    rawSourceText: 'Select the most appropriate synonym of the underlined word: She remained <u>RESILIENT</u> during adversity.',
    cbtTextEn: 'Select the most appropriate synonym of the underlined word: She remained [underline:RESILIENT] during adversity.',
    cbtTextHi: null,
    answerOption: 'B',
    answerSource: 'OFFICIAL_PDF_HIGHLIGHT (Page 21 green highlight)',
    correctionNotes: 'Detected vector underline beneath span, converted to Flutter [underline:RESILIENT] marker, and enforced Section 4 textHi = null.',
  },
];

export const CODEBASE_MODULES: PipelineModuleDescriptor[] = [
  {
    path: 'pipeline.py',
    category: 'root',
    title: 'Master Pipeline Orchestrator & CLI',
    responsibility: 'Coordinates page-by-page extraction, SQLite checkpointing, self-correction, 9-layer quality gate evaluation, and CBT JSON + HTML/JSON/CSV report generation.',
    keyExports: ['U7SSCPipeline', 'PipelineExecutionArtifact', 'main'],
    codePreview: `class U7SSCPipeline:
    """Production PDF-to-CBT conversion and verification orchestrator."""
    def __init__(self, config: Optional[PipelineConfig] = None) -> None:
        self.config = config or PipelineConfig()
        self.loader = PDFLoader(self.config)
        self.classifier = PDFClassifier(self.config, self.loader)
        self.text_extractor = TextExtractor()
        self.ocr_engine = ModularOCREngine(self.config)
        self.layout_analyzer = LayoutAnalyzer()
        self.math_extractor = MathExtractor()
        self.diagram_extractor = DiagramExtractor(self.config, self.loader)
        self.rich_detector = RichTextDetector()
        self.question_parser = QuestionParser(self.config)
        self.answer_verifier = AnswerKeyVerifier()
        self.verification_engine = SourceVerificationEngine(self.config, self.answer_verifier)
        self.ai_manager = AIManager(self.config)
        self.self_correction = SelfCorrectionEngine(
            self.config, self.verification_engine,
            ai_assist_callback=self.ai_manager.assist_question_recovery,
        )
        self.cbt_formatter = U7CBTFormatter(self.config)
        self.schema_validator = SchemaValidator(self.config)
        self.quality_gate = ZeroToleranceQualityGate(self.config, self.verification_engine)`,
  },
  {
    path: 'config.py',
    category: 'root',
    title: 'Hardware Budget & Schema Adapter Configuration',
    responsibility: 'Reads environment variables safely, enforces 4-core / 7.8 GB RAM caps, masks Gemini API keys, and defines SchemaAdapterConfig for FullTest.js.',
    keyExports: ['PipelineConfig', 'ResourceConfig', 'AIConfig', 'QualityPolicyConfig', 'SchemaAdapterConfig'],
    codePreview: `@dataclass
class ResourceConfig:
    """Hardware and memory budget settings tuned for 4 Cores / ~7.8 GB RAM / No GPU."""
    max_workers: int = field(default_factory=lambda: _env_int("U7_MAX_WORKERS", 2))
    max_memory_mb: int = field(default_factory=lambda: _env_int("U7_MAX_MEMORY_MB", 5500))
    page_batch_size: int = field(default_factory=lambda: _env_int("U7_PAGE_BATCH_SIZE", 5))
    render_dpi: int = field(default_factory=lambda: _env_int("U7_RENDER_DPI", 200))
    enable_gc_per_page: bool = True`,
  },
  {
    path: 'core/pdf_classifier.py',
    category: 'core',
    title: 'Universal PDF & Page Classifier',
    responsibility: 'Classifies pages into TEXT_BASED, SCANNED, IMAGE_ONLY, or HYBRID using char counts, image coverage ratios, KaTeX font detection, and vector drawing density.',
    keyExports: ['PDFClassifier', 'DEVANAGARI_REGEX', 'KATEX_FONT_KEYWORDS'],
    codePreview: `if char_count < 25 and image_count >= 1 and coverage_ratio >= 0.65:
    category = PDFCategory.SCANNED
    recommended_method = "ocr_auto"
elif char_count >= 25 and ((image_count >= 2 and coverage_ratio >= 0.20) or has_katex or vector_drawing_count >= 150):
    category = PDFCategory.HYBRID
    recommended_method = "vector_math_reconstructor" if has_katex else "hybrid_text_and_ocr"`,
  },
  {
    path: 'core/math_extractor.py',
    category: 'core',
    title: 'Detached KaTeX Reconstructor & Unicode Math Normalizer',
    responsibility: 'Reconstructs vertically offset KaTeX superscripts/subscripts and converts all mathematical notation to strict Unicode without LaTeX markup.',
    keyExports: ['MathExtractor', 'MathExtractionResult', 'SUPERSCRIPT_MAP', 'SUBSCRIPT_MAP'],
    codePreview: `# Detect spatial superscript / subscript relative to previous normal span
if prev_span is not None and sp.font_size <= median_size * 0.82 and abs(sp.bbox.x0 - prev_span.bbox.x1) <= 6.0:
    prev_mid_y = (prev_span.bbox.y0 + prev_span.bbox.y1) / 2.0
    curr_mid_y = (sp.bbox.y0 + sp.bbox.y1) / 2.0
    if (prev_mid_y - curr_mid_y) >= 1.8:
        is_spatial_super = True
        had_detached_katex = True`,
  },
  {
    path: 'core/diagram_extractor.py',
    category: 'core',
    title: 'Matrix Vector Clusterer & Padded Option Crop Extractor',
    responsibility: 'Clusters 16+ contiguous vector drawing paths into matrix diagrams and applies 6.0 pt safety padding around option crops.',
    keyExports: ['DiagramExtractor'],
    codePreview: `def pad_option_crop_bbox(
    self, bbox: BoundingBox, page_width: float = 595.0, page_height: float = 842.0, pad_pt: float = 6.0
) -> BoundingBox:
    return BoundingBox(
        page_number=bbox.page_number,
        x0=max(0.0, bbox.x0 - pad_pt),
        y0=max(0.0, bbox.y0 - pad_pt),
        x1=min(page_width, bbox.x1 + pad_pt),
        y1=min(page_height, bbox.y1 + pad_pt),
    )`,
  },
  {
    path: 'core/option_parser.py',
    category: 'core',
    title: 'Stateful Multi-Line Option & Answer Highlight Parser',
    responsibility: 'Parses single-line, inline, and multi-line options (A-D / 1-4) and captures official PDF response sheet highlights.',
    keyExports: ['OptionParser'],
    codePreview: `# If we are already inside an option, this line is a multi-line continuation of current_opt_id
if current_opt_id is not None:
    raw_option_groups[current_opt_id].append(line)
else:
    stem_lines.append(line)`,
  },
  {
    path: 'core/rich_text_detector.py',
    category: 'core',
    title: 'Vector Underline & Flutter Rich-Text Detector',
    responsibility: 'Intersects horizontal vector segments beneath text spans to detect underlines and emits Flutter markers ([bold:...], [underline:...], /strike/) without HTML <u> tags.',
    keyExports: ['RichTextDetector'],
    codePreview: `if sp.is_strikethrough:
    formatted = f"/{formatted}/"
if sp.is_underlined:
    formatted = f"[underline:{formatted}]"
if sp.is_bold:
    formatted = f"[bold:{formatted}]"`,
  },
  {
    path: 'core/source_verification_engine.py',
    category: 'core',
    title: 'Side-by-Side Source Verification Engine',
    responsibility: 'Compares original vs extracted question, options, passage, math, diagrams, formatting, and numbering with full SHA-256 and coordinate traceability.',
    keyExports: ['SourceVerificationEngine'],
    codePreview: `class SourceVerificationEngine:
    """Performs side-by-side field comparisons between original PDF evidence and extracted CBT representations."""
    def verify_question(self, question: ExtractedQuestion) -> QuestionVerificationResult: ...`,
  },
  {
    path: 'core/self_correction_engine.py',
    category: 'core',
    title: 'Autonomous Self-Correction Engine',
    responsibility: 'Bounded retry loop that classifies errors, switches extraction strategies, optionally invokes selective Gemini Vision, and re-verifies against source evidence.',
    keyExports: ['SelfCorrectionEngine'],
    codePreview: `# Re-run mandatory Source Verification Engine on candidate
candidate_ver = self.verification_engine.verify_question(candidate_q)
after_snap = self._snapshot_question(candidate_q)`,
  },
  {
    path: 'core/answer_key_verifier.py',
    category: 'core',
    title: 'Independent Answer-Key Verifier',
    responsibility: 'Tracks official answer sources, detects conflicts, and strictly rejects AI-generated or untraceable answers.',
    keyExports: ['AnswerKeyVerifier'],
    codePreview: `if evidence.source_type == AnswerSourceType.AI_SUGGESTED_UNVERIFIED:
    issues.append(f"Q{q_num}: Answer came from AI_SUGGESTED_UNVERIFIED; AI answers are strictly forbidden.")
    return False, issues`,
  },
  {
    path: 'core/quality_gate.py',
    category: 'core',
    title: '9-Layer Zero-Tolerance Quality Gate',
    responsibility: 'Enforces Layers 1 through 9 across the entire shift. Holds shift in BLOCKED if any single mandatory validation issue remains unresolved.',
    keyExports: ['ZeroToleranceQualityGate'],
    codePreview: `all_prior_layers_passed = all(layer.passed for layer in shift_layers)
all_questions_verified = (
    status_counts[VerificationStatus.VERIFIED.value] == expected_total_questions
    and len(unresolved_q_nums) == 0 and len(missing_nums) == 0
)
gate_passed = all_prior_layers_passed and all_questions_verified`,
  },
  {
    path: 'ai/gemini_adapter.py',
    category: 'ai',
    title: 'Official Google GenAI SDK Adapter',
    responsibility: 'Connects to public Gemini API models via google-genai SDK with configurable model ID, RPM rate-limiting, retries, token tracking, and offline disable mode.',
    keyExports: ['GeminiAdapter', 'GeminiResponse', 'TokenUsageStats'],
    codePreview: `from google import genai
from google.genai import types

response = client.models.generate_content(
    model=model_id,
    contents=contents,
    config=types.GenerateContentConfig(temperature=0.0, system_instruction=system_instruction),
)`,
  },
  {
    path: 'ai/model_capability_detector.py',
    category: 'ai',
    title: 'Gemini Model Capability Detector',
    responsibility: 'Verifies SDK availability and warns if internal AI Studio preview codenames (Hydrogen/Neon/Carbon/Argon) are configured instead of public API model IDs.',
    keyExports: ['ModelCapabilityDetector', 'ModelCapabilityReport'],
    codePreview: `NON_PUBLIC_INTERNAL_CODENAMES = ("hydrogen", "neon", "carbon", "argon")`,
  },
  {
    path: 'formatters/u7_cbt_formatter.py',
    category: 'formatters',
    title: 'U7 Academy CBT Formatter & Schema Adapter',
    responsibility: 'Formats verified questions into root-level questions[] and metadata-only sections[] with configurable FullTest.js field bindings.',
    keyExports: ['U7CBTFormatter'],
    codePreview: `return {
    ad.root_metadata_key: { ... },
    ad.root_sections_key: formatted_sections,
    ad.root_questions_key: formatted_questions,
}`,
  },
  {
    path: 'formatters/schema_validator.py',
    category: 'formatters',
    title: 'U7 CBT Schema & Character Limit Validator',
    responsibility: 'Rejects nested sections[].questions, enforces 20k/1k/5k character caps, and validates Section 4 English-only textHi: null rules.',
    keyExports: ['SchemaValidator', 'SchemaValidationOutcome'],
    codePreview: `if "questions" in sec:
    errors.append("Section contains forbidden nested 'questions' array. Questions must reside strictly in root 'questions'.")`,
  },
  {
    path: 'database/local_database.py',
    category: 'database',
    title: 'SQLite Checkpoint & Error Learning Database',
    responsibility: 'Stores page-level resumable job checkpoints and historical self-correction records locally without touching production MongoDB or AWS.',
    keyExports: ['LocalPipelineDatabase'],
    codePreview: `CREATE TABLE IF NOT EXISTS pipeline_checkpoints (
    job_id TEXT PRIMARY KEY,
    source_filename TEXT NOT NULL,
    source_sha256 TEXT NOT NULL,
    total_pages INTEGER NOT NULL,
    last_completed_page INTEGER NOT NULL, ...
)`,
  },
  {
    path: 'reporting/html_report.py',
    category: 'reporting',
    title: 'Side-by-Side HTML Verification Report Writer',
    responsibility: 'Generates standalone side-by-side HTML reports comparing raw PDF source evidence against extracted CBT output.',
    keyExports: ['HTMLVerificationReportWriter'],
    codePreview: `class HTMLVerificationReportWriter:
    """Renders side-by-side HTML verification reports for human and QA audit."""`,
  },
  {
    path: 'tests/regression/test_pilot_2026_10_01_shift1.py',
    category: 'tests',
    title: '01 Oct 2026 Tier-1 Shift 1 Pilot Regression Suite',
    responsibility: 'Tests detached KaTeX math, matrix vector clustering, 6pt option crops, multi-line options, and the 76/15/9 pilot distribution.',
    keyExports: ['TestPilot20261001Shift1Regressions'],
    codePreview: `self.assertEqual(initial_report.status_counts[VerificationStatus.VERIFIED.value], 76)
self.assertEqual(initial_report.status_counts[VerificationStatus.MISMATCH.value], 15)
self.assertEqual(initial_report.status_counts[VerificationStatus.NEEDS_REVIEW.value], 9)`,
  },
];
