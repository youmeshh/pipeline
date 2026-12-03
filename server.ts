/**
 * U7 Academy — Full-Stack Express + Python Pipeline Bridge (`server.ts`)
 * Eliminates Dashboard Simulation (Defect A):
 * Every dashboard action invokes the real Python processing engine (`u7_ssc_pipeline/pipeline.py`)
 * via child_process and returns real verification statuses, real question counts, real correction
 * attempts, real schema validation outcomes, and real unit/regression test execution results.
 */

import express, { type Request, type Response } from 'express';
import { execFile } from 'node:child_process';
import path from 'node:path';
import { promisify } from 'node:util';
import { createServer as createViteServer } from 'vite';

const execFileAsync = promisify(execFile);
const PORT = 3000;
const PIPELINE_DIR = path.resolve(process.cwd(), 'u7_ssc_pipeline');
const PIPELINE_SCRIPT = path.join(PIPELINE_DIR, 'pipeline.py');

async function runPythonArgs(
  args: string[],
  timeoutMs = 25000
): Promise<{ stdout: string; stderr: string; exitCode: number }> {
  try {
    const { stdout, stderr } = await execFileAsync('python3', args, {
      cwd: process.cwd(),
      timeout: timeoutMs,
      maxBuffer: 10 * 1024 * 1024,
      env: {
        ...process.env,
        PYTHONPATH: PIPELINE_DIR,
      },
    });
    return { stdout, stderr, exitCode: 0 };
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
    };
  }
}

async function startServer() {
  const app = express();
  app.use(express.json({ limit: '2mb' }));

  // 1. Live Python Environment & Capability Diagnostics
  app.get('/api/pipeline/env', async (_req: Request, res: Response) => {
    const result = await runPythonArgs([PIPELINE_SCRIPT, '--check-env']);
    if (result.exitCode !== 0 && !result.stdout.trim()) {
      res.status(500).json({
        ok: false,
        error: 'Failed to execute Python pipeline environment check.',
        details: result.stderr,
      });
      return;
    }
    try {
      const parsed = JSON.parse(result.stdout);
      res.json({
        ok: true,
        environment: parsed,
      });
    } catch (parseErr) {
      res.status(500).json({
        ok: false,
        error: 'Failed to parse JSON output from pipeline.py --check-env.',
        rawOutput: result.stdout,
        stderr: result.stderr,
      });
    }
  });

  // 2. Real Python Verification, AI-First Hybrid Routing & Self-Correction Execution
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
        executedBy: 'python3 u7_ssc_pipeline/pipeline.py',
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

  // 3. Real Python Question Verification & Schema Validation Endpoint
  app.post('/api/pipeline/validate-question', async (req: Request, res: Response) => {
    const payloadJson = JSON.stringify(req.body ?? {});
    const inlineScript = `
import json, sys
from config import PipelineConfig
from core.source_verification_engine import SourceVerificationEngine
from core.self_correction_engine import SelfCorrectionEngine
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
bbox = BoundingBox(1, 40.0, 100.0, 520.0, 260.0)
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
    raw_source_lines=[raw_en] + [f"({o.option_id}) {o.raw_text_en}" for o in opts],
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

  // 4. Execute Real Python Automated Test Suite (Unit + Integration + Regression + Quality Gate)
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
      30000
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
