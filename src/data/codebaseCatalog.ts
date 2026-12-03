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
    ruleSummary:
      '100% source question coverage across all pages without sequence gaps (supports dynamic shift counts and non-1-indexed original numbering Q201..Q300, Q2101..Q2200).',
    blockingCondition:
      'Any missing normalized or original PDF question number in sequence blocks the shift.',
  },
  {
    layerNumber: 2,
    layerName: 'Text and Option Verification',
    passed: true,
    status: 'VERIFIED',
    ruleSummary:
      '12-dimension multi-source cross-verification (Native PDF + Local OCR + Gemini Vision), variable sequential options (A..F), bilingual parity, and strict textHi: null on English Comprehension.',
    blockingCondition:
      'Altered numeric values, multi-source disagreement, missing option, or non-null Hindi in English Comprehension.',
  },
  {
    layerNumber: 3,
    layerName: 'Mathematical Verification',
    passed: true,
    status: 'VERIFIED',
    ruleSummary:
      'Detached KaTeX span reconstruction into clean Unicode (√, ÷, ×, −, ², ³, °, ∠, ≅, π, θ) with zero LaTeX markup.',
    blockingCondition:
      'Any residual LaTeX command (\\frac, \\sqrt, \\times, $) or unmapped PUA glyph.',
  },
  {
    layerNumber: 4,
    layerName: 'Diagram Verification',
    passed: true,
    status: 'VERIFIED',
    ruleSummary:
      'Embedded raster extraction, 16+ vector path matrix clustering, 6.0 pt padded option crops, and Gemini Vision diagram correspondence verification.',
    blockingCondition:
      'Visual question missing linked original diagram crop or SVG option parity.',
  },
  {
    layerNumber: 5,
    layerName: 'Rich-Text Verification',
    passed: true,
    status: 'VERIFIED',
    ruleSummary:
      'Vector underline intersection and configurable Flutter markers ([bold:...], [underline:...], /strike/ or **...**, __...__) with zero HTML <u> tags.',
    blockingCondition:
      'Any raw HTML formatting tag (<u>, <b>, <s>) or lost underline formatting in CBT output.',
  },
  {
    layerNumber: 6,
    layerName: 'Answer-Key Verification',
    passed: true,
    status: 'VERIFIED',
    ruleSummary:
      'Traceable official answer evidence (OFFICIAL_PDF_HIGHLIGHT, OFFICIAL_ANSWER_KEY_TABLE, OFFICIAL_CHALLENGE_SHEET) supporting A..F and configurable multi-correct answers.',
    blockingCondition:
      'Missing answer evidence, conflicting keys, or AI_SUGGESTED_UNVERIFIED source.',
  },
  {
    layerNumber: 7,
    layerName: 'Schema Verification',
    passed: true,
    status: 'VERIFIED',
    ruleSummary:
      'Flat root questions[], metadata-only sections[], char limits (20,000 question / 1,000 option / 5,000 explanation), and explicit PENDING_LOCAL_INTEGRATION status for FullTest.js.',
    blockingCondition:
      'Nested sections[].questions or exceeded character limits.',
  },
  {
    layerNumber: 8,
    layerName: 'Duplicate and Sequence Verification',
    passed: true,
    status: 'VERIFIED',
    ruleSummary:
      'Strict ascending question sequence (both normalized and original PDF numbering) and normalized stem uniqueness.',
    blockingCondition:
      'Duplicate question number, duplicate original number, or duplicate stem text.',
  },
  {
    layerNumber: 9,
    layerName: 'Final Publishing Gate',
    passed: false,
    status: 'NEEDS_REVIEW',
    ruleSummary:
      'Tamper-proof gate: freshly re-verifies every question via SourceVerificationEngine. Shift reaches READY if and only if Layers 1–8 pass and 100% of questions are VERIFIED.',
    blockingCondition:
      'Any single question in MISMATCH, NEEDS_REVIEW, MISSING, DUPLICATE, or FAILED holds shift in BLOCKED.',
  },
];

export const PILOT_REGRESSION_AUDIT_ITEMS: PilotQuestionAuditItem[] = [
  {
    questionNumber: 14,
    originalQuestionNumber: 214,
    originalNumberLabel: 'Q.214',
    sectionId: 'SEC_1_REASONING',
    sectionName: 'General Intelligence and Reasoning',
    sourcePage: 4,
    bbox: 'Page 4 (40.0, 100.0, 400.0, 265.0)',
    extractionMethod: 'pdfplumber_layout',
    initialStatus: 'MISMATCH',
    postCorrectionStatus: 'VERIFIED',
    errorCategory: 'MULTILINE_OPTION_BOUNDARY',
    rawSourceText:
      '(A) Only statement I is correct\\nand statement II is false.\\nकेवल कथन I सही है और कथन II गलत है।',
    cbtTextEn:
      'Which of the following statements are correct? | Option A: Only statement I is correct and statement II is false.',
    cbtTextHi:
      'निम्नलिखित में से कौन सा कथन सही है? | विकल्प A: केवल कथन I सही है और कथन II गलत है।',
    answerOption: 'B',
    answerSource: 'OFFICIAL_PDF_HIGHLIGHT (Page 4 green highlight)',
    correctionNotes:
      'Resolved via real re-extraction from raw_source_lines using stateful multi-line option parser.',
  },
  {
    questionNumber: 54,
    originalQuestionNumber: 254,
    originalNumberLabel: 'Q.254',
    sectionId: 'SEC_3_QUANT',
    sectionName: 'Quantitative Aptitude',
    sourcePage: 14,
    bbox: 'Page 14 (42.0, 180.0, 510.0, 295.0)',
    extractionMethod: 'vector_math_reconstructor',
    initialStatus: 'MISMATCH',
    postCorrectionStatus: 'VERIFIED',
    errorCategory: 'DETACHED_KATEX_MATH',
    rawSourceText:
      'If \\frac{x^2 + 1}{x^2} = 7 \\times \\sqrt{3} and \\angle ABC = 60^\\circ, find \\sin\\theta + \\pi \\div 2.',
    cbtTextEn:
      'If (x² + 1)/x² = 7 × √3 and ∠ABC = 60°, find sinθ + π ÷ 2.',
    cbtTextHi:
      'यदि (x² + 1)/x² = 7 × √3 और ∠ABC = 60° है, तो sinθ + π ÷ 2 का मान ज्ञात कीजिए।',
    answerOption: 'A',
    answerSource: 'OFFICIAL_PDF_HIGHLIGHT (Page 14 green highlight)',
    correctionNotes:
      'Reconstructed detached KaTeX vertical superscript spans and converted all operators to pure Unicode.',
  },
  {
    questionNumber: 82,
    originalQuestionNumber: 282,
    originalNumberLabel: 'Q.282',
    sectionId: 'SEC_4_ENGLISH',
    sectionName: 'English Comprehension',
    sourcePage: 21,
    bbox: 'Page 21 (40.0, 210.0, 515.0, 325.0)',
    extractionMethod: 'pymupdf_spans',
    initialStatus: 'MISMATCH',
    postCorrectionStatus: 'VERIFIED',
    errorCategory: 'RICH_FORMATTING_LOSS',
    rawSourceText:
      'Select the most appropriate synonym of the underlined word: She remained <u>RESILIENT</u> during adversity.',
    cbtTextEn:
      'Select the most appropriate synonym of the underlined word: She remained [underline:RESILIENT] during adversity.',
    cbtTextHi: null,
    answerOption: 'B',
    answerSource: 'OFFICIAL_PDF_HIGHLIGHT (Page 21 green highlight)',
    correctionNotes:
      'Converted HTML underline to Flutter [underline:RESILIENT] marker and enforced English Comprehension textHi = null.',
  },
];

export const CODEBASE_MODULES: PipelineModuleDescriptor[] = [
  {
    path: 'pipeline.py',
    category: 'root',
    title: 'Master Pipeline Orchestrator & CLI',
    responsibility:
      'Coordinates AI-First Hybrid routing, page-by-page extraction, SQLite checkpointing, real self-correction, 9-layer quality gate evaluation, and CBT JSON + HTML/JSON/CSV report generation.',
    keyExports: ['U7SSCPipeline', 'PipelineExecutionArtifact', 'main'],
    codePreview: `class U7SSCPipeline:
    """Production PDF-to-CBT conversion and verification orchestrator."""
    def __init__(self, config: Optional[PipelineConfig] = None) -> None:
        self.config = config or PipelineConfig()
        self.loader = PDFLoader(self.config)
        self.classifier = PDFClassifier(self.config, self.loader)
        self.ai_manager = AIManager(self.config)
        self.hybrid_router = HybridExtractionRouter(self.config, self.ai_manager)
        self.self_correction = SelfCorrectionEngine(
            self.config, self.verification_engine,
            ai_assist_callback=self.ai_manager.assist_question_recovery,
        )`,
  },
  {
    path: 'core/hybrid_router.py',
    category: 'core',
    title: 'AI-First Hybrid Extraction Router',
    responsibility:
      'Routes each question across EASY_DIGITAL_QUESTION, SCANNED_BILINGUAL_QUESTION, MATHEMATICAL_QUESTION, DIAGRAM_BASED_QUESTION, and AMBIGUOUS_BOUNDARY_QUESTION, coordinating Gemini Vision, Native PDF, and Local OCR layers.',
    keyExports: [
      'HybridExtractionRouter',
      'HybridRouteType',
      'QuestionRoutingDecision',
    ],
    codePreview: `class HybridRouteType(str, Enum):
    EASY_DIGITAL_QUESTION = "EASY_DIGITAL_QUESTION"
    SCANNED_BILINGUAL_QUESTION = "SCANNED_BILINGUAL_QUESTION"
    MATHEMATICAL_QUESTION = "MATHEMATICAL_QUESTION"
    DIAGRAM_BASED_QUESTION = "DIAGRAM_BASED_QUESTION"
    AMBIGUOUS_BOUNDARY_QUESTION = "AMBIGUOUS_BOUNDARY_QUESTION"`,
  },
  {
    path: 'config.py',
    category: 'root',
    title: 'Hardware Budget & Schema Adapter Configuration',
    responsibility:
      'Reads environment variables safely, enforces 4-core / 7.8 GB RAM caps, masks Gemini API keys, configures fallback models & response caching, and defines SchemaAdapterConfig for FullTest.js.',
    keyExports: [
      'PipelineConfig',
      'ResourceConfig',
      'AIConfig',
      'QualityPolicyConfig',
      'SchemaAdapterConfig',
    ],
    codePreview: `@dataclass
class QualityPolicyConfig:
    max_question_length: int = 20000
    max_option_length: int = 1000
    max_explanation_length: int = 5000
    min_options_per_question: int = 2
    max_options_per_question: int = 6
    allow_multiple_correct_answers: bool = False`,
  },
  {
    path: 'core/pdf_classifier.py',
    category: 'core',
    title: 'Universal PDF & Page Classifier',
    responsibility:
      'Classifies pages into TEXT_BASED, SCANNED, IMAGE_ONLY, HYBRID, CORRUPTED_OR_INCOMPLETE, or NOTICE_OR_NON_EXAM using char counts, image coverage ratios, KaTeX font detection, and vector drawing density.',
    keyExports: ['PDFClassifier', 'DEVANAGARI_REGEX', 'KATEX_FONT_KEYWORDS'],
    codePreview: `if is_corrupted or width <= 0 or height <= 0 or (char_count == 0 and image_count == 0 and vector_drawing_count == 0):
    return PageClassification(..., category=PDFCategory.CORRUPTED_OR_INCOMPLETE)
if is_notice_only:
    return PageClassification(..., category=PDFCategory.NOTICE_OR_NON_EXAM)`,
  },
  {
    path: 'core/math_extractor.py',
    category: 'core',
    title: 'Detached KaTeX Reconstructor & Unicode Math Normalizer',
    responsibility:
      'Reconstructs vertically offset KaTeX superscripts/subscripts and converts all mathematical notation to strict Unicode without LaTeX markup.',
    keyExports: [
      'MathExtractor',
      'MathExtractionResult',
      'SUPERSCRIPT_MAP',
      'SUBSCRIPT_MAP',
    ],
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
    responsibility:
      'Clusters 16+ contiguous vector drawing paths into matrix diagrams and applies 6.0 pt safety padding around option crops.',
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
    title: 'Stateful Multi-Line Variable Option & Answer Highlight Parser',
    responsibility:
      'Parses single-line, inline, and multi-line options (A-F / 1-6) without hardcoding 4 options, and captures official PDF response sheet highlights.',
    keyExports: ['OptionParser'],
    codePreview: `# Supports variable option counts (A..F) in sequential order
present_ids = [oid for oid in ("A", "B", "C", "D", "E", "F") if oid in raw_option_groups]`,
  },
  {
    path: 'core/rich_text_detector.py',
    category: 'core',
    title: 'Vector Underline & Configurable Flutter Rich-Text Detector',
    responsibility:
      'Intersects horizontal vector segments beneath text spans to detect underlines and emits configurable Flutter markers ([bold:...]/[underline:...] or **...**/__...__) without HTML <u> tags.',
    keyExports: ['RichTextDetector'],
    codePreview: `def _wrap_underline(self, value: str) -> str:
    if self.flutter_format_style == "SYMBOL_DELIMITED":
        return f"__{value}__"
    return f"[underline:{value}]"`,
  },
  {
    path: 'core/source_verification_engine.py',
    category: 'core',
    title: '12-Dimension Multi-Source Cross-Verification Engine',
    responsibility:
      'Cross-verifies Native PDF, Local OCR, and Gemini Vision outputs along with numeric token preservation, variable option counts, math, diagrams, formatting, and original vs CBT numbering.',
    keyExports: ['SourceVerificationEngine'],
    codePreview: `class SourceVerificationEngine:
    """Performs multi-source, multi-field evidence verification between original PDF artifacts,
    OCR output, Gemini Vision extraction, and final CBT representations."""
    def verify_question(self, question: ExtractedQuestion) -> QuestionVerificationResult: ...`,
  },
  {
    path: 'core/self_correction_engine.py',
    category: 'core',
    title: 'Autonomous Self-Correction Engine with Raw Re-Extraction',
    responsibility:
      'Bounded retry loop that genuinely re-parses raw_source_lines, recovers inline options, reconstructs detached KaTeX math, or invokes Gemini Vision recovery and re-verifies.',
    keyExports: ['SelfCorrectionEngine'],
    codePreview: `stem_lines, parsed_opts, _ = self.option_parser.split_question_and_options(
    reconstructed, question_number=question.question_number,
    force_english_only=(question.language_mode == LanguageMode.ENGLISH_ONLY),
)`,
  },
  {
    path: 'core/answer_key_verifier.py',
    category: 'core',
    title: 'Independent Answer-Key Verifier',
    responsibility:
      'Tracks official answer sources across A..F, supports configurable multiple correct answers, detects conflicts, and strictly rejects AI-generated or untraceable answers.',
    keyExports: ['AnswerKeyVerifier'],
    codePreview: `VALID_OPTION_IDS = {"A", "B", "C", "D", "E", "F"}
if evidence.source_type == AnswerSourceType.AI_SUGGESTED_UNVERIFIED:
    return False, [f"Q{q_num}: AI answers are strictly forbidden from passing verification."]`,
  },
  {
    path: 'core/quality_gate.py',
    category: 'core',
    title: '9-Layer Zero-Tolerance Quality Gate',
    responsibility:
      'Infers expected question counts dynamically, detects gaps in original numbering (e.g. Q201..Q300), and freshly re-verifies every question so status tampering cannot bypass the gate.',
    keyExports: ['ZeroToleranceQualityGate'],
    codePreview: `resolved_expected, missing_nums, missing_orig_nums = (
    self.infer_expected_question_sequence(questions, expected_total_questions)
)
per_q_results = [self.verification_engine.verify_question(q) for q in questions]`,
  },
  {
    path: 'ai/gemini_adapter.py',
    category: 'ai',
    title: 'Official Google GenAI SDK Adapter with Caching & Fallback',
    responsibility:
      'Connects to public Gemini API models via google-genai SDK with SHA-256 response caching, automatic fallback model retry, USD cost estimation, RPM throttling, and offline disable mode.',
    keyExports: ['GeminiAdapter', 'GeminiResponse', 'TokenUsageStats'],
    codePreview: `cache_key = self._compute_cache_key(primary_model, prompt, image_png_bytes, system_instruction)
if self.config.ai.enable_response_cache and cache_key in self._response_cache:
    self.usage.cached_requests += 1
    return self._response_cache[cache_key]`,
  },
  {
    path: 'ai/model_capability_detector.py',
    category: 'ai',
    title: 'Gemini Model Capability Detector',
    responsibility:
      'Verifies SDK availability, fallback model configuration, and warns if internal AI Studio preview codenames (Hydrogen/Neon/Carbon/Argon) are configured instead of public API model IDs.',
    keyExports: ['ModelCapabilityDetector', 'ModelCapabilityReport'],
    codePreview: `NON_PUBLIC_INTERNAL_CODENAMES = ("hydrogen", "neon", "carbon", "argon")`,
  },
  {
    path: 'formatters/u7_cbt_formatter.py',
    category: 'formatters',
    title: 'U7 Academy CBT Formatter & Schema Adapter',
    responsibility:
      'Formats verified questions into root-level questions[] and metadata-only sections[], preserving originalQuestionNumber and flagging backendSchemaIntegrationStatus.',
    keyExports: ['U7CBTFormatter'],
    codePreview: `integration_status = "VERIFIED" if ad.backend_schema_verified else "PENDING_LOCAL_INTEGRATION"`,
  },
  {
    path: 'formatters/schema_validator.py',
    category: 'formatters',
    title: 'U7 CBT Schema & Character Limit Validator',
    responsibility:
      'Rejects nested sections[].questions, enforces 20k/1k/5k character caps, supports configurable option counts (2..6) and multi-correct answers, and validates English Comprehension textHi: null rules.',
    keyExports: ['SchemaValidator', 'SchemaValidationOutcome'],
    codePreview: `if not isinstance(options, list) or not (min_opts <= len(options) <= max_opts):
    errors.append(f"Q{q_num}: Must have between {min_opts} and {max_opts} options.")`,
  },
  {
    path: 'database/local_database.py',
    category: 'database',
    title: 'SQLite Checkpoint & Error Learning Database',
    responsibility:
      'Stores page-level resumable job checkpoints and historical self-correction records locally without touching production MongoDB or AWS.',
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
    responsibility:
      'Generates standalone side-by-side HTML reports comparing raw PDF source evidence against extracted CBT output.',
    keyExports: ['HTMLVerificationReportWriter'],
    codePreview: `class HTMLVerificationReportWriter:
    """Renders side-by-side HTML verification reports for human and QA audit."""`,
  },
  {
    path: 'tests/regression/test_pilot_2026_10_01_shift1.py',
    category: 'tests',
    title: '01 Oct 2026 Tier-1 Shift 1 Pilot Regression Suite',
    responsibility:
      'Tests detached KaTeX math, matrix vector clustering, 6pt option crops, multi-line options, real raw_source_lines re-extraction, multi-source disagreement, and the 76/15/9 pilot distribution.',
    keyExports: ['TestPilot20261001Shift1Regressions'],
    codePreview: `self.assertEqual(initial_report.status_counts[VerificationStatus.VERIFIED.value], 76)
self.assertEqual(initial_report.status_counts[VerificationStatus.MISMATCH.value], 15)
self.assertEqual(initial_report.status_counts[VerificationStatus.NEEDS_REVIEW.value], 9)`,
  },
];
