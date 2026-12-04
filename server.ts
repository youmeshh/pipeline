/**
 * U7 Academy — Full-Stack Express + Python Pipeline Bridge (`server.ts`)
 *
 * Fixes:
 * 1. Defect A (No Dashboard Simulation): Every dashboard action invokes the real Python
 *    processing engine (`u7_ssc_pipeline/pipeline.py`).
 * 2. Bug #9 (Windows Compatibility `python3` vs `python` + Real PDF & Inventory Routes):
 *    - Auto-detects Python binary via `process.env.U7_PYTHON_BIN`, probing `python`, `py -3`,
 *      and `python3` (ignoring the Windows Store `WindowsApps\python3.exe` stub).
 *    - Exposes `POST /api/pipeline/process-pdf` to run `pipeline.process_pdf_file(pdfPath)` on
 *      any real local PDF file (or generate and process a real PyMuPDF sample shift PDF on demand).
 *    - Exposes `GET /api/pipeline/inventory` to inspect the local PDF corpus directory and
 *      SQLite checkpoint statuses.
 */

import express, { type Request, type Response } from 'express';
import { execFile } from 'node:child_process';
import fs from 'node:fs';
import path from 'node:path';
import { promisify } from 'node:util';
import { createServer as createViteServer } from 'vite';

const execFileAsync = promisify(execFile);
const PORT = 3000;
const PIPELINE_DIR = path.resolve(process.cwd(), 'u7_ssc_pipeline');
const PIPELINE_SCRIPT = path.join(PIPELINE_DIR, 'pipeline.py');

let cachedPythonCommand: { bin: string; baseArgs: string[] } | null = null;

/**
 * Resolve a working Python 3.10+ interpreter across Windows 10 and Linux/macOS.
 * Avoids the Microsoft Store `WindowsApps\python3.EXE` alias stub on Windows.
 */
async function resolvePythonExecutable(): Promise<{
  bin: string;
  baseArgs: string[];
}> {
  if (cachedPythonCommand) {
    return cachedPythonCommand;
  }

  const candidates: Array<{ bin: string; baseArgs: string[] }> = [];
  if (process.env.U7_PYTHON_BIN && process.env.U7_PYTHON_BIN.trim()) {
    candidates.push({ bin: process.env.U7_PYTHON_BIN.trim(), baseArgs: [] });
  }

  // On Windows (`win32`), try `python` and `py -3` BEFORE `python3` to avoid WindowsApps stub
  if (process.platform === 'win32') {
    candidates.push(
      { bin: 'python', baseArgs: [] },
      { bin: 'py', baseArgs: ['-3'] },
      { bin: 'python3', baseArgs: [] }
    );
  } else {
    candidates.push(
      { bin: 'python3', baseArgs: [] },
      { bin: 'python', baseArgs: [] }
    );
  }

  for (const cand of candidates) {
    try {
      const { stdout } = await execFileAsync(
        cand.bin,
        [
          ...cand.baseArgs,
          '-c',
          'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}:{sys.executable}")',
        ],
        { timeout: 5000 }
      );
      const out = (stdout || '').trim();
      if (
        out.startsWith('3.') &&
        !out.toLowerCase().includes('windowsapps\\python3.exe')
      ) {
        cachedPythonCommand = cand;
        return cand;
      }
    } catch {
      // Try next candidate
    }
  }

  // Fallback
  const fallback =
    process.platform === 'win32'
      ? { bin: 'python', baseArgs: [] }
      : { bin: 'python3', baseArgs: [] };
  cachedPythonCommand = fallback;
  return fallback;
}

async function runPythonArgs(
  args: string[],
  timeoutMs = 30000
): Promise<{
  stdout: string;
  stderr: string;
  exitCode: number;
  commandUsed: string;
}> {
  const py = await resolvePythonExecutable();
  const fullArgs = [...py.baseArgs, ...args];
  const commandUsed = `${py.bin} ${fullArgs.join(' ')}`;

  try {
    const { stdout, stderr } = await execFileAsync(py.bin, fullArgs, {
      cwd: process.cwd(),
      timeout: timeoutMs,
      maxBuffer: 25 * 1024 * 1024,
      env: {
        ...process.env,
        PYTHONPATH: PIPELINE_DIR,
        PYTHONIOENCODING: 'utf-8',
      },
    });
    return { stdout, stderr, exitCode: 0, commandUsed };
  } catch (err: unknown) {
    const e = err as {
      stdout?: string;
      stderr?: string;
      code?: number;
      message?: string;
    };
    return {
      stdout: e.stdout ?? '',
      stderr: e.stderr ?? e.message ?? 'Unknown Python execution error',
      exitCode: typeof e.code === 'number' ? e.code : 1,
      commandUsed,
    };
  }
}

async function startServer() {
  const app = express();
  app.use(express.json({ limit: '5mb' }));

  // 1. Live Python Environment & Capability Diagnostics
  app.get('/api/pipeline/env', async (_req: Request, res: Response) => {
    const result = await runPythonArgs([PIPELINE_SCRIPT, '--check-env']);
    if (result.exitCode !== 0 && !result.stdout.trim()) {
      res.status(500).json({
        ok: false,
        error: 'Failed to execute Python pipeline environment check.',
        details: result.stderr,
        commandUsed: result.commandUsed,
      });
      return;
    }
    try {
      const parsed = JSON.parse(result.stdout);
      res.json({
        ok: true,
        commandUsed: result.commandUsed,
        environment: parsed,
      });
    } catch {
      res.status(500).json({
        ok: false,
        error: 'Failed to parse JSON output from pipeline.py --check-env.',
        rawOutput: result.stdout,
        stderr: result.stderr,
      });
    }
  });

  // 2. Local PDF Corpus Inventory & Checkpoint Inspector (Bug #9)
  app.get('/api/pipeline/inventory', async (req: Request, res: Response) => {
    const sourceDir =
      typeof req.query.sourceDir === 'string' && req.query.sourceDir.trim()
        ? req.query.sourceDir.trim()
        : undefined;
    const args = [PIPELINE_SCRIPT, '--inventory'];
    if (sourceDir) {
      args.push('--source-dir', sourceDir);
    }

    const result = await runPythonArgs(args, 20000);
    if (!result.stdout.trim()) {
      res.status(500).json({
        ok: false,
        error: 'Failed to inspect PDF corpus inventory.',
        details: result.stderr,
      });
      return;
    }
    try {
      const parsed = JSON.parse(result.stdout);
      res.json({
        ok: true,
        executedBy: result.commandUsed,
        inventory: parsed,
      });
    } catch {
      res.status(500).json({
        ok: false,
        error: 'Failed to parse inventory JSON output.',
        rawOutput: result.stdout,
        stderr: result.stderr,
      });
    }
  });

  // 3. Process a Real PDF File end-to-end via `pipeline.process_pdf_file(pdfPath)` (Bug #9)
  app.post('/api/pipeline/process-pdf', async (req: Request, res: Response) => {
    let pdfPath =
      typeof req.body?.pdfPath === 'string' ? req.body.pdfPath.trim() : '';
    const generateSampleIfMissing = Boolean(
      req.body?.generateSampleIfMissing ?? false
    );
    const expectedQuestionsRaw = req.body?.expectedQuestions;

    // If requested, generate a real sample PyMuPDF PDF binary on disk and run `process_pdf_file()` on it
    if ((!pdfPath || !fs.existsSync(pdfPath)) && generateSampleIfMissing) {
      const sampleOutPath = path.join(
        process.cwd(),
        'workspace',
        'source_pdfs',
        'SSC_CGL_Real_PyMuPDF_Sample_Shift.pdf'
      );
      const genScript = `
import fitz
from pathlib import Path

out_path = Path(r"""${sampleOutPath}""")
out_path.parent.mkdir(parents=True, exist_ok=True)
doc = fitz.open()
page = doc.new_page(width=595, height=842)

# Top chrome header (should be filtered by LayoutAnalyzer)
page.insert_text((40, 45), "Your Personal Exams Guide - 01 Oct 2026 Shift 1", fontsize=10)
page.insert_text((480, 45), "Q 201-225", fontsize=10)

# Section 1 Bilingual Question Q.201 with statement sub-items 1. and 2. and trailing parenthetical Hindi + Correct Ans: B
page.insert_text((32, 115), "201. Study the following statements and select the right cost:", fontsize=11)
page.insert_text((48, 132), "1. First item costs Rs. 540", fontsize=10)
page.insert_text((48, 147), "2. Second item costs Rs. 540", fontsize=10)
page.insert_text((32, 164), "निम्नलिखित कथनों का अध्ययन करें और सही लागत चुनें:", fontsize=10)
page.insert_text((36, 184), "(A) Rs. 960 (960 रुपये)", fontsize=10)
page.insert_text((240, 183.7), "(B) Rs. 1080 (1080 रुपये)", fontsize=10)
page.insert_text((36, 204), "(C) Rs. 1120 (1120 रुपये)", fontsize=10)
page.insert_text((240, 204), "(D) Rs. 1250 (1250 रुपये)", fontsize=10)
page.insert_text((505, 204), "Correct Ans: B", fontsize=10)

# Section 4 English Comprehension Question Q.276 with vector underline and Correct Ans: C
page.insert_text((32, 250), "Section : English Comprehension", fontsize=11)
page.insert_text((32, 275), "276. Select the most appropriate synonym of the underlined word RESILIENT.", fontsize=11)
# Draw a vector horizontal underline directly beneath RESILIENT
page.draw_line(fitz.Point(348, 277), fitz.Point(404, 277), color=(0, 0, 0), width=1.0)
page.insert_text((36, 298), "(A) Fragile", fontsize=10)
page.insert_text((180, 298), "(B) Rigid", fontsize=10)
page.insert_text((36, 318), "(C) Strong", fontsize=10)
page.insert_text((180, 318), "(D) Weak", fontsize=10)
page.insert_text((505, 318), "Correct Ans: C", fontsize=10)

# Footer chrome (should be filtered)
page.insert_text((270, 860), "Page 1 / 1", fontsize=9)
doc.save(str(out_path))
doc.close()
print(str(out_path))
`;
      const genRes = await runPythonArgs(['-c', genScript], 15000);
      if (genRes.exitCode === 0 && genRes.stdout.trim()) {
        pdfPath = genRes.stdout.trim();
      }
    }

    if (!pdfPath) {
      res.status(400).json({
        ok: false,
        error: 'Please provide a valid local pdfPath (or set generateSampleIfMissing: true).',
      });
      return;
    }

    if (!fs.existsSync(pdfPath)) {
      res.status(404).json({
        ok: false,
        error: `PDF file not found on disk: ${pdfPath}`,
      });
      return;
    }

    const args = [PIPELINE_SCRIPT, '--pdf', pdfPath, '--json-full'];
    if (
      expectedQuestionsRaw !== undefined &&
      expectedQuestionsRaw !== null &&
      Number.isFinite(Number(expectedQuestionsRaw)) &&
      Number(expectedQuestionsRaw) > 0
    ) {
      args.push('--expected-questions', String(Number(expectedQuestionsRaw)));
    }

    const result = await runPythonArgs(args, 120000);
    if (!result.stdout.trim()) {
      res.status(500).json({
        ok: false,
        error: 'Python process_pdf_file execution failed.',
        details: result.stderr,
        commandUsed: result.commandUsed,
      });
      return;
    }

    try {
      const payload = JSON.parse(result.stdout);
      res.json({
        ok: true,
        executedBy: result.commandUsed,
        ...payload,
      });
    } catch {
      res.status(500).json({
        ok: false,
        error: 'Invalid JSON returned from pipeline.py --pdf --json-full.',
        rawOutput: result.stdout,
        stderr: result.stderr,
      });
    }
  });

  // 4. Real Python Verification, AI-First Hybrid Routing & Self-Correction Diagnostic Execution
  app.post('/api/pipeline/run-diagnostic', async (req: Request, res: Response) => {
    const enableSelfCorrection =
      req.body?.enableSelfCorrection !== undefined
        ? Boolean(req.body.enableSelfCorrection)
        : true;
    const fixtureSizeRaw = Number(req.body?.fixtureSize ?? 10);
    const fixtureSize = Number.isFinite(fixtureSizeRaw)
      ? Math.max(4, Math.min(100, Math.round(fixtureSizeRaw)))
      : 10;

    const args = [
      PIPELINE_SCRIPT,
      '--run-diagnostic-fixture',
      '--fixture-size',
      String(fixtureSize),
    ];
    if (!enableSelfCorrection) {
      args.push('--no-self-correction');
    }

    const result = await runPythonArgs(args, 30000);
    if (!result.stdout.trim()) {
      res.status(500).json({
        ok: false,
        error: 'Python pipeline diagnostic execution failed.',
        details: result.stderr,
      });
      return;
    }

    try {
      const payload = JSON.parse(result.stdout);
      res.json({
        ok: true,
        executedBy: result.commandUsed,
        ...payload,
      });
    } catch {
      res.status(500).json({
        ok: false,
        error: 'Invalid JSON returned from Python pipeline execution.',
        rawOutput: result.stdout,
        stderr: result.stderr,
      });
    }
  });

  // 5. Real Python Question Verification & Authoritative FullTest.js Schema Validation Endpoint
  app.post('/api/pipeline/validate-question', async (req: Request, res: Response) => {
    const payloadJson = JSON.stringify(req.body ?? {});
    const inlineScript = `
import json, sys
from config import PipelineConfig
from core.source_verification_engine import SourceVerificationEngine
from core.self_correction_engine import SelfCorrectionEngine
from core.text_extractor import ReconstructedLine
from formatters.u7_cbt_formatter import U7CBTFormatter
from formatters.schema_validator import SchemaValidator
from models.extracted_question import (
    AnswerEvidence, AnswerSourceType, BoundingBox, ExtractedOption,
    ExtractedQuestion, ExtractionMethod, LanguageMode
)
from models.source_document import PDFCategory, SourceDocumentMetadata

data = json.loads(sys.argv[1])
cfg = PipelineConfig()
cfg.quality.allow_multiple_correct_answers = bool(data.get("allowMultipleCorrect", False))

q_num = int(data.get("questionNumber", 1))
orig_num = int(data.get("originalQuestionNumber", q_num))
sec_id = str(data.get("sectionId", "SEC_1_REASONING"))
is_en = (sec_id == "SEC_4_ENGLISH" or "ENGLISH" in sec_id.upper() or data.get("languageMode") == "ENGLISH_ONLY")
lang = LanguageMode.ENGLISH_ONLY if is_en else LanguageMode.BILINGUAL_EN_HI

raw_opts = data.get("options") or []
bbox = BoundingBox(1, 36.0, 115.0, 520.0, 260.0)
opts = []
selected_ids = []
for idx, item in enumerate(raw_opts):
    oid = str(item.get("id", "ABCDEF"[idx] if idx < 6 else str(idx + 1))).strip().upper()
    t_en = str(item.get("textEn", ""))
    t_hi = item.get("textHi", None)
    is_corr = bool(item.get("isCorrect", False))
    if is_corr:
        selected_ids.append(oid)
    opts.append(ExtractedOption(
        option_id=oid,
        raw_text_en=t_en,
        text_en=t_en,
        raw_text_hi=t_hi,
        text_hi=t_hi,
        is_correct=is_corr,
        bbox=bbox,
    ))

ans_src_str = str(data.get("answerSourceType", "OFFICIAL_PDF_HIGHLIGHT"))
try:
    ans_src = AnswerSourceType(ans_src_str)
except ValueError:
    ans_src = AnswerSourceType.OFFICIAL_PDF_HIGHLIGHT

text_en = str(data.get("textEn", ""))
text_hi = data.get("textHi", None)
raw_en = str(data.get("rawTextEn", text_en))

raw_source_lines = [ReconstructedLine(1, raw_en, bbox)] + [
    ReconstructedLine(1, f"({o.option_id}) {o.raw_text_en}", bbox) for o in opts
]

q = ExtractedQuestion(
    question_id=f"LIVE_Q{q_num:03d}",
    question_number=q_num,
    original_question_number=orig_num,
    original_number_label=f"Q.{orig_num}",
    section_id=sec_id,
    section_name="English Comprehension" if is_en else "Bilingual Exam Section",
    language_mode=lang,
    source_filename="Live_Python_Verification_Input.pdf",
    source_sha256="f" * 64,
    source_page=1,
    question_bbox=bbox,
    reading_order_index=1,
    raw_text_en=raw_en,
    text_en=text_en,
    raw_text_hi=text_hi,
    text_hi=text_hi,
    options=opts,
    expected_option_count=len(opts) if len(opts) >= 2 else 4,
    answer_evidence=AnswerEvidence(
        question_number=q_num,
        selected_option_ids=selected_ids,
        source_type=ans_src,
        source_reference="Live Inspector Answer Evidence",
        confidence=1.0,
    ) if selected_ids else None,
    raw_source_lines=raw_source_lines,
)

verifier = SourceVerificationEngine(cfg)
initial_ver = verifier.verify_question(q)

run_corr = bool(data.get("applySelfCorrection", False))
corr_rec_dict = None
final_q = q
final_ver = initial_ver
if run_corr and initial_ver.status.value != "VERIFIED":
    sc = SelfCorrectionEngine(cfg, verifier)
    final_q, final_ver, corr_rec = sc.attempt_self_correction(q, initial_ver)
    corr_rec_dict = corr_rec.to_dict()

doc_meta = SourceDocumentMetadata(
    file_path="Live_Python_Verification_Input.pdf",
    filename="Live_Python_Verification_Input.pdf",
    sha256_hash="f" * 64,
    file_size_bytes=1024,
    total_pages=1,
    overall_category=PDFCategory.TEXT_BASED,
)
formatter = U7CBTFormatter(cfg)
validator = SchemaValidator(cfg)
cbt_payload = formatter.format_shift_cbt_payload(
    doc_metadata=doc_meta,
    questions=[final_q],
    verifications=[final_ver],
    publish_status="READY" if final_ver.status.value == "VERIFIED" else "BLOCKED",
)
schema_out = validator.validate_cbt_payload(cbt_payload)

print(json.dumps({
    "initialVerification": initial_ver.to_dict(),
    "finalVerification": final_ver.to_dict(),
    "correctionRecord": corr_rec_dict,
    "schemaValidation": schema_out.to_dict(),
    "formattedQuestion": cbt_payload["questions"][0] if cbt_payload.get("questions") else None,
    "examMetadata": cbt_payload.get("examMetadata"),
}))
`;
    const result = await runPythonArgs(['-c', inlineScript, payloadJson], 15000);
    if (!result.stdout.trim()) {
      res.status(500).json({
        ok: false,
        error: 'Python question verification failed.',
        details: result.stderr,
      });
      return;
    }
    try {
      res.json({
        ok: true,
        ...JSON.parse(result.stdout),
      });
    } catch {
      res.status(500).json({
        ok: false,
        error: 'Failed to parse Python validator output.',
        rawOutput: result.stdout,
        stderr: result.stderr,
      });
    }
  });

  // 6. Execute Real Python Automated Test Suite (Unit + Integration + Regression + Quality Gate)
  app.get('/api/pipeline/run-tests', async (_req: Request, res: Response) => {
    const result = await runPythonArgs(
      [
        '-m',
        'unittest',
        'discover',
        '-s',
        'u7_ssc_pipeline/tests',
        '-p',
        'test_*.py',
        '-v',
      ],
      45000
    );
    const combinedOutput = `${result.stdout}\n${result.stderr}`.trim();
    const ranMatch = combinedOutput.match(/Ran (\d+) tests in ([0-9.]+)s/);
    const totalTests = ranMatch ? Number(ranMatch[1]) : 0;
    const durationSec = ranMatch ? Number(ranMatch[2]) : 0;
    const passed = result.exitCode === 0 && /OK/.test(combinedOutput);

    res.json({
      ok: true,
      passed,
      exitCode: result.exitCode,
      totalTests,
      durationSec,
      commandUsed: result.commandUsed,
      outputLog: combinedOutput,
    });
  });

  if (process.env.NODE_ENV !== 'production') {
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: 'spa',
    });
    app.use(vite.middlewares);
  } else {
    const distPath = path.join(process.cwd(), 'dist');
    app.use(express.static(distPath));
    app.get('*', (_req, res) => {
      res.sendFile(path.join(distPath, 'index.html'));
    });
  }

  app.listen(PORT, '0.0.0.0', () => {
    console.log(
      `U7 Academy Full-Stack Pipeline Server running on http://0.0.0.0:${PORT}`
    );
  });
}

startServer();
