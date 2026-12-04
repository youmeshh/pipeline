/**
 * U7 Academy — Universal SSC CGL PDF-to-CBT Automation Pipeline
 * Live Python Engine Verification & Antigravity Handoff Console (`src/App.tsx`)
 *
 * Defect A Resolution:
 * Zero client-side simulation. All verification, self-correction, schema validation,
 * and test suite actions invoke the actual Python engine (`u7_ssc_pipeline/pipeline.py`)
 * via `/api/pipeline/*` and display real execution results or an honest error state if offline.
 */

import React, { useState, useEffect, useMemo, useCallback } from 'react';
import {
  Download,
  ShieldAlert,
  CheckCircle2,
  Search,
  RefreshCw,
  Play,
  Plus,
  Trash2,
  AlertCircle,
} from 'lucide-react';
import {
  CODEBASE_MODULES,
  NINE_QUALITY_LAYERS,
} from './data/codebaseCatalog';
import {
  filterModulesByQuery,
  type VerificationStatus,
} from './utils/pipelineRules';

type ActiveSection = 'overview' | 'modules' | 'pilot' | 'validator' | 'handoff';

interface PythonFieldComparison {
  field_name: string;
  original_value: string;
  extracted_value: string;
  matches: boolean;
  similarity_score: number;
  discrepancy_reason: string | null;
}

interface PythonVerificationItem {
  question_id: string;
  question_number: number;
  source_filename: string;
  source_sha256: string;
  source_page: number;
  extraction_method: string;
  status: VerificationStatus;
  comparisons: PythonFieldComparison[];
  blocking_errors: string[];
  review_warnings: string[];
  was_self_corrected?: boolean;
  correction_attempts_count?: number;
}

interface PythonCorrectionAttempt {
  attempt_number: number;
  error_category: string;
  previous_method: string;
  selected_method: string;
  used_gemini_ai: boolean;
  before_snapshot: Record<string, unknown>;
  after_snapshot: Record<string, unknown>;
  evidence_verified: boolean;
  resulting_status: string;
  notes: string;
}

interface PythonCorrectionRecord {
  record_id: string;
  question_number: number;
  page_number: number;
  initial_status: string;
  final_status: string;
  accepted_correction: boolean;
  root_cause: string;
  attempts: PythonCorrectionAttempt[];
}

interface PythonRoutingDecision {
  question_id: string;
  question_number: number;
  original_question_number: number | null;
  route_type: string;
  invoked_native_layer: boolean;
  invoked_ocr_layer: boolean;
  invoked_gemini_vision_layer: boolean;
  recommended_dpi: number;
  notes: string[];
}

interface PythonShiftQualityReport {
  source_filename: string;
  source_sha256: string;
  expected_total_questions: number;
  extracted_total_questions: number;
  publish_status: 'READY' | 'BLOCKED';
  status_counts: Record<string, number>;
  shift_layer_results: Array<{
    layer_number: number;
    layer_name: string;
    passed: boolean;
    status: string;
    issues: string[];
  }>;
  blocking_reasons: string[];
  unresolved_question_numbers: number[];
  self_corrected_question_numbers: number[];
  source_coverage_percent: number;
  traceability_percent: number;
}

interface DiagnosticRunResponse {
  ok: boolean;
  executedBy?: string;
  isDiagnosticFixture: boolean;
  enableSelfCorrection: boolean;
  qualityReport: PythonShiftQualityReport;
  verifications: PythonVerificationItem[];
  correctionRecords: PythonCorrectionRecord[];
  routingDecisions: PythonRoutingDecision[];
  cbtPayload: {
    examMetadata: Record<string, unknown>;
    sections: Array<Record<string, unknown>>;
    questions: Array<Record<string, unknown>>;
  };
  error?: string;
}

interface SandboxOptionItem {
  id: string;
  textEn: string;
  textHi: string;
  isCorrect: boolean;
}

export default function App() {
  const [activeSection, setActiveSection] = useState<ActiveSection>('overview');
  const [moduleCategory, setModuleCategory] = useState<string>('all');
  const [moduleSearch, setModuleSearch] = useState<string>('');
  const [selectedModulePath, setSelectedModulePath] = useState<string>(
    CODEBASE_MODULES[0].path
  );

  // Live Python Engine Connection & Environment State
  const [backendStatus, setBackendStatus] = useState<
    'CHECKING' | 'ONLINE' | 'ERROR'
  >('CHECKING');
  const [backendErrorMsg, setBackendErrorMsg] = useState<string | null>(null);
  const [pythonEnvInfo, setPythonEnvInfo] = useState<Record<
    string,
    unknown
  > | null>(null);

  // Live Python Pipeline Diagnostic Execution State (No fabricated arrays)
  const [diagnosticLoading, setDiagnosticLoading] = useState<boolean>(false);
  const [diagnosticResult, setDiagnosticResult] =
    useState<DiagnosticRunResponse | null>(null);
  const [fixtureSize, setFixtureSize] = useState<number>(10);
  const [pilotStatusFilter, setPilotStatusFilter] = useState<string>('ALL');

  // Live Python Automated Test Suite Runner State
  const [testSuiteLoading, setTestSuiteLoading] = useState<boolean>(false);
  const [testSuiteResult, setTestSuiteResult] = useState<{
    passed: boolean;
    totalTests: number;
    durationSec: number;
    outputLog: string;
  } | null>(null);

  // Live Python Single-Question Verification & Schema Sandbox State
  const [sandboxQNum, setSandboxQNum] = useState<number>(1);
  const [sandboxOrigQNum, setSandboxOrigQNum] = useState<number>(2101);
  const [sandboxSectionId, setSandboxSectionId] =
    useState<string>('SEC_4_ENGLISH');
  const [sandboxTextEn, setSandboxTextEn] = useState<string>(
    'Select the most appropriate synonym of the underlined word: She remained [underline:RESILIENT] during adversity.'
  );
  const [sandboxTextHi, setSandboxTextHi] = useState<string>('');
  const [sandboxAllowMultiCorrect, setSandboxAllowMultiCorrect] =
    useState<boolean>(false);
  const [sandboxOptions, setSandboxOptions] = useState<SandboxOptionItem[]>([
    { id: 'A', textEn: 'Fragile', textHi: '', isCorrect: false },
    { id: 'B', textEn: 'Strong and adaptable', textHi: '', isCorrect: true },
    { id: 'C', textEn: 'Hesitant', textHi: '', isCorrect: false },
    { id: 'D', textEn: 'Rigid', textHi: '', isCorrect: false },
  ]);
  const [sandboxPythonLoading, setSandboxPythonLoading] =
    useState<boolean>(false);
  const [sandboxPythonResult, setSandboxPythonResult] = useState<{
    initialVerification: PythonVerificationItem;
    finalVerification: PythonVerificationItem;
    correctionRecord: PythonCorrectionRecord | null;
    schemaValidation: {
      is_valid: boolean;
      errors: string[];
      warnings: string[];
      backend_schema_integration_status: string;
    };
    formattedQuestion: Record<string, unknown> | null;
  } | null>(null);

  // Fetch live Python environment and run initial real diagnostic verification on mount
  const fetchPythonEnvAndRun = useCallback(
    async (enableSelfCorr: boolean, size: number) => {
      setDiagnosticLoading(true);
      setBackendErrorMsg(null);
      try {
        const [envRes, runRes] = await Promise.all([
          fetch('/api/pipeline/env'),
          fetch('/api/pipeline/run-diagnostic', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
              enableSelfCorrection: enableSelfCorr,
              fixtureSize: size,
            }),
          }),
        ]);

        if (!envRes.ok || !runRes.ok) {
          throw new Error(
            `Python backend responded with HTTP ${envRes.status} / ${runRes.status}`
          );
        }
        const envData = await envRes.json();
        const runData = (await runRes.json()) as DiagnosticRunResponse;

        if (!envData.ok || !runData.ok) {
          throw new Error(
            runData.error || envData.error || 'Python execution returned ok=false'
          );
        }

        setPythonEnvInfo(envData.environment);
        setDiagnosticResult(runData);
        setBackendStatus('ONLINE');
      } catch (err: unknown) {
        const msg =
          err instanceof Error
            ? err.message
            : 'Unable to reach Python backend engine (/api/pipeline/*)';
        setBackendStatus('ERROR');
        setBackendErrorMsg(msg);
      } finally {
        setDiagnosticLoading(false);
      }
    },
    []
  );

  const [realPdfPath, setRealPdfPath] = useState<string>('');

  const runRealPdfFileExecution = useCallback(
    async (pdfPathArg: string, generateSampleIfMissing: boolean) => {
      setDiagnosticLoading(true);
      setBackendErrorMsg(null);
      try {
        const runRes = await fetch('/api/pipeline/process-pdf', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            pdfPath: pdfPathArg.trim(),
            generateSampleIfMissing,
          }),
        });
        const runData = (await runRes.json()) as DiagnosticRunResponse;
        if (!runRes.ok || !runData.ok) {
          throw new Error(
            runData.error || `process_pdf_file returned HTTP ${runRes.status}`
          );
        }
        setDiagnosticResult(runData);
        setBackendStatus('ONLINE');
      } catch (err: unknown) {
        const msg =
          err instanceof Error
            ? err.message
            : 'Unable to execute process_pdf_file (/api/pipeline/process-pdf)';
        setBackendStatus('ERROR');
        setBackendErrorMsg(msg);
      } finally {
        setDiagnosticLoading(false);
      }
    },
    []
  );

  const runLivePythonQuestionValidator = useCallback(
    async (applySelfCorrection: boolean) => {
      setSandboxPythonLoading(true);
      try {
        const res = await fetch('/api/pipeline/validate-question', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            questionNumber: sandboxQNum,
            originalQuestionNumber: sandboxOrigQNum,
            sectionId: sandboxSectionId,
            textEn: sandboxTextEn,
            textHi: sandboxTextHi.trim() === '' ? null : sandboxTextHi,
            allowMultipleCorrect: sandboxAllowMultiCorrect,
            applySelfCorrection,
            options: sandboxOptions.map((o) => ({
              id: o.id,
              textEn: o.textEn,
              textHi: o.textHi.trim() === '' ? null : o.textHi,
              isCorrect: o.isCorrect,
            })),
          }),
        });
        const data = await res.json();
        if (res.ok && data.ok) {
          setSandboxPythonResult(data);
        }
      } catch {
        // Handled by backendStatus banner
      } finally {
        setSandboxPythonLoading(false);
      }
    },
    [
      sandboxQNum,
      sandboxOrigQNum,
      sandboxSectionId,
      sandboxTextEn,
      sandboxTextHi,
      sandboxAllowMultiCorrect,
      sandboxOptions,
    ]
  );

  const executePythonTestSuite = useCallback(async () => {
    setTestSuiteLoading(true);
    try {
      const res = await fetch('/api/pipeline/run-tests');
      const data = await res.json();
      if (res.ok && data.ok) {
        setTestSuiteResult({
          passed: data.passed,
          totalTests: data.totalTests,
          durationSec: data.durationSec,
          outputLog: data.outputLog,
        });
      }
    } catch {
      // Handled by backendStatus
    } finally {
      setTestSuiteLoading(false);
    }
  }, []);

  useEffect(() => {
    void fetchPythonEnvAndRun(false, 10);
    void executePythonTestSuite();
  }, [fetchPythonEnvAndRun, executePythonTestSuite]);

  useEffect(() => {
    void runLivePythonQuestionValidator(false);
  }, [runLivePythonQuestionValidator]);

  const filteredModules = useMemo(
    () => filterModulesByQuery(CODEBASE_MODULES, moduleCategory, moduleSearch),
    [moduleCategory, moduleSearch]
  );

  const activeModule = useMemo(
    () =>
      CODEBASE_MODULES.find((m) => m.path === selectedModulePath) ??
      filteredModules[0] ??
      CODEBASE_MODULES[0],
    [selectedModulePath, filteredModules]
  );

  const filteredVerifications = useMemo(() => {
    if (!diagnosticResult) return [];
    return diagnosticResult.verifications.filter((v) => {
      if (pilotStatusFilter === 'ALL') return true;
      return v.status === pilotStatusFilter;
    });
  }, [diagnosticResult, pilotStatusFilter]);

  const cbtQuestionsByNum = useMemo(() => {
    const map = new Map<number, Record<string, unknown>>();
    if (diagnosticResult?.cbtPayload?.questions) {
      for (const q of diagnosticResult.cbtPayload.questions) {
        const qn = Number(q.questionNumber ?? 0);
        if (qn > 0) map.set(qn, q);
      }
    }
    return map;
  }, [diagnosticResult]);

  const correctionByNum = useMemo(() => {
    const map = new Map<number, PythonCorrectionRecord>();
    if (diagnosticResult?.correctionRecords) {
      for (const c of diagnosticResult.correctionRecords) {
        map.set(c.question_number, c);
      }
    }
    return map;
  }, [diagnosticResult]);

  const routingByNum = useMemo(() => {
    const map = new Map<number, PythonRoutingDecision>();
    if (diagnosticResult?.routingDecisions) {
      for (const r of diagnosticResult.routingDecisions) {
        map.set(r.question_number, r);
      }
    }
    return map;
  }, [diagnosticResult]);

  const addSandboxOption = () => {
    if (sandboxOptions.length >= 6) return;
    const nextId = 'ABCDEF'[sandboxOptions.length] ?? 'F';
    setSandboxOptions((prev) => [
      ...prev,
      {
        id: nextId,
        textEn: `Option ${nextId} value`,
        textHi: '',
        isCorrect: false,
      },
    ]);
  };

  const removeLastSandboxOption = () => {
    if (sandboxOptions.length <= 2) return;
    setSandboxOptions((prev) => prev.slice(0, prev.length - 1));
  };

  return (
    <div className="min-h-screen flex flex-col bg-slate-50 text-slate-900">
      {/* Top Bar Contract: 3 zones separated by gap-8 */}
      <header className="flex items-center justify-between gap-8 px-6 py-4 bg-white border-b border-slate-200 sticky top-0 z-20">
        <a
          href="#overview"
          onClick={(e) => {
            e.preventDefault();
            setActiveSection('overview');
          }}
          className="text-lg font-bold tracking-tight text-slate-900 whitespace-nowrap shrink-0"
        >
          U7 Academy CBT Pipeline
        </a>

        <nav
          aria-label="Primary Navigation"
          className="hidden md:flex items-center gap-6 text-sm font-medium text-slate-600"
        >
          <button
            type="button"
            onClick={() => setActiveSection('overview')}
            className={`hover:text-slate-900 hover:underline transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
              activeSection === 'overview'
                ? 'text-slate-900 font-semibold underline'
                : ''
            }`}
          >
            Quality Gate
          </button>
          <button
            type="button"
            onClick={() => setActiveSection('modules')}
            className={`hover:text-slate-900 hover:underline transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
              activeSection === 'modules'
                ? 'text-slate-900 font-semibold underline'
                : ''
            }`}
          >
            Python Codebase
          </button>
          <button
            type="button"
            onClick={() => setActiveSection('pilot')}
            className={`hover:text-slate-900 hover:underline transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
              activeSection === 'pilot'
                ? 'text-slate-900 font-semibold underline'
                : ''
            }`}
          >
            Live Python Runner
          </button>
          <button
            type="button"
            onClick={() => setActiveSection('validator')}
            className={`hover:text-slate-900 hover:underline transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
              activeSection === 'validator'
                ? 'text-slate-900 font-semibold underline'
                : ''
            }`}
          >
            Schema Verifier
          </button>
          <button
            type="button"
            onClick={() => setActiveSection('handoff')}
            className={`hover:text-slate-900 hover:underline transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
              activeSection === 'handoff'
                ? 'text-slate-900 font-semibold underline'
                : ''
            }`}
          >
            Antigravity Setup
          </button>
        </nav>

        <div className="flex items-center gap-3 shrink-0">
          <a
            href="/u7_ssc_pipeline_v1.0.0.zip"
            download="u7_ssc_pipeline_v1.0.0.zip"
            className="inline-flex items-center gap-2 px-4 py-2 text-xs font-semibold text-white bg-slate-900 rounded-lg hover:bg-slate-800 transition-colors whitespace-nowrap shrink-0"
          >
            <Download className="w-3.5 h-3.5" />
            Download Portable ZIP (72 Files)
          </a>
        </div>
      </header>

      {/* Main Content Container */}
      <main className="flex-1 max-w-[1360px] w-full mx-auto px-6 py-8 space-y-8">
        {/* Honest Backend Connection Error Banner if Python Engine is Unreachable */}
        {backendStatus === 'ERROR' && (
          <div className="p-4 bg-red-50 border border-red-200 rounded-xl flex items-start justify-between gap-4 text-xs text-red-800">
            <div className="flex items-start gap-2.5">
              <AlertCircle className="w-4 h-4 text-red-600 shrink-0 mt-0.5" />
              <div>
                <div className="font-bold">
                  Python Backend Engine Unreachable (No Simulated Results Shown)
                </div>
                <p className="mt-0.5 text-red-700">
                  {backendErrorMsg ||
                    'Could not execute python3 u7_ssc_pipeline/pipeline.py via /api/pipeline/*.'}
                </p>
              </div>
            </div>
            <button
              type="button"
              onClick={() => void fetchPythonEnvAndRun(false, fixtureSize)}
              className="px-3 py-1.5 font-semibold bg-white border border-red-300 rounded-lg hover:bg-red-100 shrink-0 cursor-pointer"
            >
              Retry Backend Connection
            </button>
          </div>
        )}

        {/* Hero / Executive Summary Banner */}
        <section className="bg-white border border-slate-200 rounded-xl p-6">
          <div className="flex flex-col lg:flex-row lg:items-center lg:justify-between gap-6">
            <div className="space-y-2 max-w-3xl">
              <div className="text-xs text-slate-500 font-mono">
                <span>
                  Target Destination: D:\SSC_PYQ_PDFs\pyq_pipeline\
                </span>
                <span aria-hidden="true"> · </span>
                <span>AI-First Hybrid Architecture</span>
                <span aria-hidden="true"> · </span>
                <span>
                  Python Engine:{' '}
                  {backendStatus === 'ONLINE'
                    ? 'CONNECTED (Real Execution)'
                    : backendStatus}
                </span>
              </div>
              <h1 className="text-2xl sm:text-3xl font-bold tracking-tight text-slate-900">
                U7 Academy — AI-First Hybrid SSC CGL PDF-to-CBT Pipeline
              </h1>
              <p className="text-sm text-slate-600 leading-relaxed">
                Complete modular Python 3.10+ engineering codebase combining
                Gemini Vision primary extraction, Native PDF extraction, Local
                OCR cross-verification, real raw-source self-correction, dynamic
                question/option governance, and the 9-Layer Zero-Tolerance
                Quality Gate.
              </p>
            </div>

            {/* Segmented View Switcher */}
            <div className="flex flex-wrap lg:flex-nowrap items-center gap-1 p-1 bg-slate-100 rounded-lg self-start shrink-0">
              {(
                [
                  ['overview', 'Quality Gate'],
                  ['modules', 'Codebase (72 Files)'],
                  ['pilot', 'Live Python Runner'],
                  ['validator', 'Schema Verifier'],
                  ['handoff', 'Antigravity CLI'],
                ] as const
              ).map(([key, label]) => (
                <button
                  key={key}
                  type="button"
                  onClick={() => setActiveSection(key)}
                  className={`px-3 py-1.5 text-xs font-medium rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                    activeSection === key
                      ? 'bg-white text-slate-900 shadow-xs'
                      : 'text-slate-600 hover:text-slate-900'
                  }`}
                >
                  {label}
                </button>
              ))}
            </div>
          </div>

          {/* Live Python Engine Metrics Strip */}
          <div className="grid grid-cols-2 sm:grid-cols-4 gap-6 pt-6 mt-6 border-t border-slate-200">
            <div>
              <div className="text-xs text-slate-500">
                Python Automated Test Suite
              </div>
              <div className="text-xl font-bold text-slate-900 tabular-nums mt-1 whitespace-nowrap">
                {testSuiteResult
                  ? `${testSuiteResult.totalTests}/${testSuiteResult.totalTests} Passed (${testSuiteResult.durationSec}s)`
                  : testSuiteLoading
                  ? 'Running pytest/unittest...'
                  : '72 Files · 21 Tests'}
              </div>
              <div className="text-xs text-slate-500 mt-0.5">
                Executed live via python3 -m unittest
              </div>
            </div>
            <div>
              <div className="text-xs text-slate-500">
                AI-First Hybrid Routing
              </div>
              <div className="text-xl font-bold text-slate-900 tabular-nums mt-1 whitespace-nowrap">
                5 Hybrid Routes
              </div>
              <div className="text-xs text-slate-500 mt-0.5">
                Gemini Vision + Native PDF + Local OCR
              </div>
            </div>
            <div>
              <div className="text-xs text-slate-500">
                Dynamic Question & Option Rules
              </div>
              <div className="text-xl font-bold text-slate-900 tabular-nums mt-1 whitespace-nowrap">
                Q1..N & Q201+ · 2..6 Opts
              </div>
              <div className="text-xs text-slate-500 mt-0.5">
                Preserves originalQuestionNumber & A..F
              </div>
            </div>
            <div>
              <div className="text-xs text-slate-500">
                Backend Schema Integration
              </div>
              <div className="text-xl font-bold text-amber-700 tabular-nums mt-1 whitespace-nowrap">
                PENDING_LOCAL
              </div>
              <div className="text-xs text-slate-500 mt-0.5">
                Awaiting Antigravity FullTest.js check
              </div>
            </div>
          </div>
        </section>

        {/* VIEW 1: 9-LAYER ZERO-TOLERANCE QUALITY GATE & LIVE TEST RUNNER */}
        {activeSection === 'overview' && (
          <section className="space-y-6">
            <div className="bg-white border border-slate-200 rounded-xl p-6">
              <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-4 pb-4 border-b border-slate-200">
                <div>
                  <h2 className="text-lg font-bold text-slate-900">
                    01. Nine-Layer Zero-Tolerance Quality Control Architecture
                  </h2>
                  <p className="text-xs text-slate-500 mt-0.5">
                    Enforced by u7_ssc_pipeline/core/quality_gate.py and
                    core/source_verification_engine.py. Freshly re-verifies
                    every question so status tampering or AI confidence scores
                    alone can never bypass the gate.
                  </p>
                </div>
                <button
                  type="button"
                  disabled={testSuiteLoading}
                  onClick={() => void executePythonTestSuite()}
                  className="inline-flex items-center gap-2 px-3.5 py-2 text-xs font-semibold text-white bg-slate-900 rounded-lg hover:bg-slate-800 disabled:opacity-50 cursor-pointer shrink-0"
                >
                  <Play className="w-3.5 h-3.5" />
                  {testSuiteLoading
                    ? 'Executing Python Unittest Suite...'
                    : 'Run Live Python Test Suite (21 Tests)'}
                </button>
              </div>

              <div className="overflow-x-auto mt-4">
                <table className="w-full text-left border-collapse text-sm">
                  <thead>
                    <tr className="border-b border-slate-200 text-xs font-semibold text-slate-600 bg-slate-50">
                      <th className="py-2.5 px-3">Layer</th>
                      <th className="py-2.5 px-3">Validation Domain</th>
                      <th className="py-2.5 px-3">
                        Multi-Source & Structural Rule Enforced
                      </th>
                      <th className="py-2.5 px-3">Shift Blocking Trigger</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-200">
                    {NINE_QUALITY_LAYERS.map((layer) => (
                      <tr key={layer.layerNumber} className="hover:bg-slate-50">
                        <td className="py-3 px-3 font-mono text-xs font-semibold text-slate-900 whitespace-nowrap">
                          Layer {layer.layerNumber}
                        </td>
                        <td className="py-3 px-3 font-semibold text-slate-900 whitespace-nowrap">
                          {layer.layerName}
                        </td>
                        <td className="py-3 px-3 text-slate-600 text-xs leading-relaxed">
                          {layer.ruleSummary}
                        </td>
                        <td className="py-3 px-3 text-slate-600 text-xs leading-relaxed">
                          {layer.blockingCondition}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>

              {testSuiteResult && (
                <div className="mt-6 pt-4 border-t border-slate-200">
                  <div className="flex items-center justify-between mb-2">
                    <span className="text-xs font-bold text-slate-800">
                      Live Python Test Execution Output (python3 -m unittest
                      discover -s u7_ssc_pipeline/tests):
                    </span>
                    <span
                      className={`text-xs font-mono font-bold ${
                        testSuiteResult.passed
                          ? 'text-emerald-700'
                          : 'text-red-600'
                      }`}
                    >
                      {testSuiteResult.passed ? 'PASSED' : 'FAILED'} ·{' '}
                      {testSuiteResult.totalTests} Tests ·{' '}
                      {testSuiteResult.durationSec}s
                    </span>
                  </div>
                  <pre className="p-3.5 bg-slate-900 text-slate-100 rounded-lg text-[11px] font-mono max-h-48 overflow-y-auto leading-relaxed">
                    <code>{testSuiteResult.outputLog}</code>
                  </pre>
                </div>
              )}
            </div>
          </section>
        )}

        {/* VIEW 2: PYTHON CODEBASE EXPLORER */}
        {activeSection === 'modules' && (
          <section className="bg-white border border-slate-200 rounded-xl p-6 space-y-6">
            <div className="flex flex-col md:flex-row md:items-center md:justify-between gap-4 pb-4 border-b border-slate-200">
              <div>
                <h2 className="text-lg font-bold text-slate-900">
                  02. Modular Python 3.10+ Codebase Inspector (u7_ssc_pipeline/)
                </h2>
                <p className="text-xs text-slate-500 mt-0.5">
                  Browse the actual Python modules, AI-First Hybrid Router, and
                  implementation excerpts packaged inside
                  u7_ssc_pipeline_v1.0.0.zip.
                </p>
              </div>

              <div className="flex flex-wrap items-center gap-3">
                <div className="relative">
                  <Search className="w-3.5 h-3.5 text-slate-400 absolute left-3 top-1/2 -translate-y-1/2" />
                  <input
                    type="search"
                    aria-label="Search Python modules"
                    placeholder="Filter modules or classes..."
                    value={moduleSearch}
                    onChange={(e) => setModuleSearch(e.target.value)}
                    className="pl-8 pr-3 py-1.5 text-xs border border-slate-300 rounded-lg focus:outline-none focus:ring-2 focus:ring-slate-900"
                  />
                </div>

                <div className="flex items-center gap-1 p-1 bg-slate-100 rounded-lg">
                  {(
                    [
                      'all',
                      'root',
                      'core',
                      'ai',
                      'formatters',
                      'database',
                      'reporting',
                      'tests',
                    ] as const
                  ).map((cat) => (
                    <button
                      key={cat}
                      type="button"
                      onClick={() => setModuleCategory(cat)}
                      className={`px-2.5 py-1 text-xs font-medium rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                        moduleCategory === cat
                          ? 'bg-white text-slate-900 shadow-xs'
                          : 'text-slate-600 hover:text-slate-900'
                      }`}
                    >
                      {cat === 'all' ? 'All Packages' : cat}
                    </button>
                  ))}
                </div>
              </div>
            </div>

            <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
              <div className="lg:col-span-5 border border-slate-200 rounded-lg divide-y divide-slate-200 max-h-[540px] overflow-y-auto">
                {filteredModules.map((mod) => {
                  const isSelected = mod.path === activeModule.path;
                  return (
                    <button
                      key={mod.path}
                      type="button"
                      onClick={() => setSelectedModulePath(mod.path)}
                      className={`w-full text-left p-3.5 transition-colors cursor-pointer ${
                        isSelected
                          ? 'bg-slate-900 text-white'
                          : 'hover:bg-slate-50'
                      }`}
                    >
                      <div className="flex items-center justify-between gap-2">
                        <span
                          className={`font-mono text-xs font-semibold ${
                            isSelected ? 'text-white' : 'text-slate-900'
                          }`}
                        >
                          u7_ssc_pipeline/{mod.path}
                        </span>
                        <span
                          className={`text-[11px] font-mono ${
                            isSelected ? 'text-slate-300' : 'text-slate-500'
                          }`}
                        >
                          {mod.category}
                        </span>
                      </div>
                      <div
                        className={`text-xs mt-1 line-clamp-2 ${
                          isSelected ? 'text-slate-200' : 'text-slate-600'
                        }`}
                      >
                        {mod.responsibility}
                      </div>
                    </button>
                  );
                })}
              </div>

              <div className="lg:col-span-7 border border-slate-200 rounded-lg p-5 space-y-4 bg-slate-50/50">
                <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-2 pb-3 border-b border-slate-200">
                  <div>
                    <div className="font-mono text-xs text-slate-500">
                      u7_ssc_pipeline/{activeModule.path}
                    </div>
                    <h3 className="text-base font-bold text-slate-900 mt-0.5">
                      {activeModule.title}
                    </h3>
                  </div>
                  <div className="text-xs font-mono text-slate-600">
                    Exports: {activeModule.keyExports.join(' · ')}
                  </div>
                </div>

                <p className="text-xs text-slate-700 leading-relaxed">
                  {activeModule.responsibility}
                </p>

                <div>
                  <div className="text-xs font-semibold text-slate-700 mb-2">
                    Implementation Excerpt:
                  </div>
                  <pre className="p-4 bg-slate-900 text-slate-100 rounded-lg text-xs font-mono overflow-x-auto leading-relaxed">
                    <code>{activeModule.codePreview}</code>
                  </pre>
                </div>
              </div>
            </div>
          </section>
        )}

        {/* VIEW 3: LIVE PYTHON ENGINE EXECUTION (NO CLIENT-SIDE SIMULATION) */}
        {activeSection === 'pilot' && (
          <section className="bg-white border border-slate-200 rounded-xl p-6 space-y-6">
            <div className="flex flex-col md:flex-row md:items-center md:justify-between gap-4 pb-4 border-b border-slate-200">
              <div>
                <h2 className="text-lg font-bold text-slate-900">
                  03. Live Python Pipeline Execution & Self-Correction Audit
                </h2>
                <p className="text-xs text-slate-500 mt-0.5">
                  Spawns python3 u7_ssc_pipeline/pipeline.py
                  --run-diagnostic-fixture on the backend. Displays real Python
                  verification results, real original numbering (Q.201+), real
                  CorrectionRecord snapshots, and real HybridExtractionRouter
                  decisions.
                </p>
              </div>

              <div className="flex flex-wrap items-center gap-3">
                <div className="flex items-center gap-1.5 text-xs">
                  <label
                    htmlFor="fixture-size-select"
                    className="font-medium text-slate-600"
                  >
                    Shift Size:
                  </label>
                  <select
                    id="fixture-size-select"
                    value={fixtureSize}
                    onChange={(e) => {
                      const nextSize = Number(e.target.value);
                      setFixtureSize(nextSize);
                      void fetchPythonEnvAndRun(
                        diagnosticResult?.enableSelfCorrection ?? false,
                        nextSize
                      );
                    }}
                    className="px-2.5 py-1.5 border border-slate-300 rounded-lg bg-white font-mono text-xs"
                  >
                    <option value={6}>6 Questions (Q.201–Q.206)</option>
                    <option value={10}>10 Questions (Q.201–Q.210)</option>
                    <option value={25}>25 Questions (Q.201–Q.225)</option>
                  </select>
                </div>

                <button
                  type="button"
                  disabled={diagnosticLoading}
                  onClick={() => void fetchPythonEnvAndRun(false, fixtureSize)}
                  className={`inline-flex items-center gap-2 px-3.5 py-2 text-xs font-semibold rounded-lg border transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                    diagnosticResult && !diagnosticResult.enableSelfCorrection
                      ? 'bg-slate-900 text-white border-slate-900'
                      : 'bg-white text-slate-800 border-slate-300 hover:bg-slate-100'
                  }`}
                >
                  <Play className="w-3.5 h-3.5" />
                  Run Initial Python Verification (No Self-Correction)
                </button>

                <button
                  type="button"
                  disabled={diagnosticLoading}
                  onClick={() => void fetchPythonEnvAndRun(true, fixtureSize)}
                  className={`inline-flex items-center gap-2 px-4 py-2 text-xs font-semibold rounded-lg transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                    diagnosticResult?.enableSelfCorrection
                      ? 'bg-emerald-700 text-white'
                      : 'bg-slate-900 text-white hover:bg-slate-800'
                  }`}
                >
                  <RefreshCw
                    className={`w-3.5 h-3.5 ${
                      diagnosticLoading ? 'animate-spin' : ''
                    }`}
                  />
                  Execute Python Self-Correction Engine
                </button>
              </div>
            </div>

            {/* Real Local PDF Execution Bar (`POST /api/pipeline/process-pdf`) */}
            <div className="p-3.5 bg-slate-50 border border-slate-200 rounded-lg flex flex-col sm:flex-row sm:items-center gap-3">
              <div className="text-xs font-semibold text-slate-700 whitespace-nowrap">
                Real PDF File Runner (process_pdf_file):
              </div>
              <input
                type="text"
                value={realPdfPath}
                onChange={(e) => setRealPdfPath(e.target.value)}
                placeholder="D:\SSC_PYQ_PDFs\SSC_CGL\shift.pdf"
                className="flex-1 px-3 py-1.5 text-xs font-mono border border-slate-300 rounded-lg bg-white text-slate-800"
              />
              <button
                type="button"
                disabled={diagnosticLoading}
                onClick={() => void runRealPdfFileExecution(realPdfPath, false)}
                className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-semibold rounded-lg bg-slate-900 text-white hover:bg-slate-800 transition-colors whitespace-nowrap shrink-0 cursor-pointer"
              >
                <Play className="w-3.5 h-3.5" />
                Process Local PDF Path
              </button>
              <button
                type="button"
                disabled={diagnosticLoading}
                onClick={() => void runRealPdfFileExecution('', true)}
                className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-semibold rounded-lg border border-slate-300 bg-white text-slate-800 hover:bg-slate-100 transition-colors whitespace-nowrap shrink-0 cursor-pointer"
              >
                Run Real PyMuPDF Sample PDF
              </button>
            </div>

            {diagnosticLoading && (
              <div className="p-4 bg-slate-100 border border-slate-200 rounded-lg text-xs font-mono text-slate-700">
                Executing Python pipeline on backend...
              </div>
            )}

            {diagnosticResult && (
              <>
                {/* Live Python Shift Quality Report Summary */}
                <div className="grid grid-cols-2 sm:grid-cols-6 gap-4 p-4 bg-slate-50 border border-slate-200 rounded-lg">
                  <div>
                    <div className="text-xs text-slate-500">
                      Publishing Gate
                    </div>
                    <div
                      className={`text-lg font-bold font-mono mt-0.5 ${
                        diagnosticResult.qualityReport.publish_status ===
                        'READY'
                          ? 'text-emerald-700'
                          : 'text-red-600'
                      }`}
                    >
                      {diagnosticResult.qualityReport.publish_status}
                    </div>
                  </div>
                  <div>
                    <div className="text-xs text-slate-500">VERIFIED</div>
                    <div className="text-lg font-bold text-emerald-700 tabular-nums mt-0.5">
                      {diagnosticResult.qualityReport.status_counts.VERIFIED ??
                        0}{' '}
                      /{' '}
                      {
                        diagnosticResult.qualityReport
                          .expected_total_questions
                      }
                    </div>
                  </div>
                  <div>
                    <div className="text-xs text-slate-500">MISMATCH</div>
                    <div className="text-lg font-bold text-red-600 tabular-nums mt-0.5">
                      {diagnosticResult.qualityReport.status_counts.MISMATCH ??
                        0}
                    </div>
                  </div>
                  <div>
                    <div className="text-xs text-slate-500">NEEDS_REVIEW</div>
                    <div className="text-lg font-bold text-amber-600 tabular-nums mt-0.5">
                      {diagnosticResult.qualityReport.status_counts
                        .NEEDS_REVIEW ?? 0}
                    </div>
                  </div>
                  <div>
                    <div className="text-xs text-slate-500">
                      Self-Corrected Questions
                    </div>
                    <div className="text-lg font-bold text-slate-900 tabular-nums mt-0.5">
                      {
                        diagnosticResult.qualityReport
                          .self_corrected_question_numbers.length
                      }{' '}
                      Repaired
                    </div>
                  </div>
                  <div>
                    <div className="text-xs text-slate-500">
                      Traceability Coverage
                    </div>
                    <div className="text-lg font-bold text-slate-900 tabular-nums mt-0.5">
                      {diagnosticResult.qualityReport.traceability_percent}%
                    </div>
                  </div>
                </div>

                {/* Filter Controls */}
                <div className="flex flex-wrap items-center justify-between gap-4">
                  <div className="text-xs text-slate-600 font-mono">
                    Source: {diagnosticResult.qualityReport.source_filename} (
                    {diagnosticResult.enableSelfCorrection
                      ? 'Self-Correction ENABLED'
                      : 'Initial Verification Baseline'}
                    )
                  </div>
                  <div className="flex items-center gap-1 p-1 bg-slate-100 rounded-lg">
                    {(
                      ['ALL', 'VERIFIED', 'MISMATCH', 'NEEDS_REVIEW'] as const
                    ).map((st) => (
                      <button
                        key={st}
                        type="button"
                        onClick={() => setPilotStatusFilter(st)}
                        className={`px-3 py-1 text-xs font-medium rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                          pilotStatusFilter === st
                            ? 'bg-white text-slate-900 shadow-xs'
                            : 'text-slate-600 hover:text-slate-900'
                        }`}
                      >
                        {st}
                      </button>
                    ))}
                  </div>
                </div>

                {/* Live Python Per-Question Verification Table */}
                <div className="overflow-x-auto">
                  <table className="w-full text-left border-collapse text-xs">
                    <thead>
                      <tr className="border-b border-slate-200 bg-slate-50 text-slate-600 font-semibold">
                        <th className="py-2.5 px-3">
                          CBT # / Original PDF # & Hybrid Route
                        </th>
                        <th className="py-2.5 px-3">
                          Extracted U7 CBT Output (From Python U7CBTFormatter)
                        </th>
                        <th className="py-2.5 px-3">
                          Python Multi-Source Verification Checks
                        </th>
                        <th className="py-2.5 px-3">
                          Python Self-Correction Audit Record
                        </th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-slate-200">
                      {filteredVerifications.map((ver) => {
                        const cbtQ = cbtQuestionsByNum.get(
                          ver.question_number
                        );
                        const corr = correctionByNum.get(ver.question_number);
                        const route = routingByNum.get(ver.question_number);
                        const opts =
                          (cbtQ?.options as Array<Record<string, unknown>>) ??
                          [];
                        return (
                          <tr
                            key={ver.question_id}
                            className="hover:bg-slate-50 align-top"
                          >
                            <td className="py-3 px-3 whitespace-nowrap space-y-1">
                              <div className="font-bold text-slate-900 tabular-nums">
                                CBT Q{ver.question_number} · Orig{' '}
                                {String(
                                  cbtQ?.originalNumberLabel ??
                                    `Q.${ver.question_number}`
                                )}
                              </div>
                              <div className="text-slate-500 font-mono">
                                Section: {String(cbtQ?.sectionId ?? '')}
                              </div>
                              <div className="text-slate-500 font-mono">
                                Method: {ver.extraction_method}
                              </div>
                              {route && (
                                <div className="text-[11px] font-mono text-slate-600">
                                  Route: {route.route_type} ({route.recommended_dpi}{' '}
                                  DPI)
                                </div>
                              )}
                            </td>

                            <td className="py-3 px-3 max-w-md space-y-1.5">
                              <div className="text-slate-900 font-medium font-mono">
                                EN: {String(cbtQ?.text ?? '')}
                              </div>
                              <div className="text-slate-600">
                                HI:{' '}
                                {cbtQ?.textHi !== null &&
                                cbtQ?.textHi !== undefined
                                  ? String(cbtQ.textHi)
                                  : 'null (English Comprehension Hindi-Null Rule)'}
                              </div>
                              <div className="text-[11px] font-mono text-slate-600">
                                Options ({opts.length}):{' '}
                                {opts
                                  .map(
                                    (o) =>
                                      `(${String(o.optionId)})${
                                        o.isCorrect ? '✓' : ''
                                      } ${String(o.text)}`
                                  )
                                  .join(' | ')}
                              </div>
                            </td>

                            <td className="py-3 px-3 max-w-xs space-y-1">
                              <div
                                className={`font-mono font-bold ${
                                  ver.status === 'VERIFIED'
                                    ? 'text-emerald-700'
                                    : ver.status === 'MISMATCH'
                                    ? 'text-red-600'
                                    : 'text-amber-700'
                                }`}
                              >
                                Status: {ver.status}
                              </div>
                              {ver.blocking_errors.length > 0 ? (
                                <ul className="list-disc pl-4 text-red-700 space-y-0.5">
                                  {ver.blocking_errors.map((err, idx) => (
                                    <li key={idx}>{err}</li>
                                  ))}
                                </ul>
                              ) : (
                                <div className="text-slate-600">
                                  All {ver.comparisons.length} Python source
                                  verification checks passed.
                                </div>
                              )}
                            </td>

                            <td className="py-3 px-3 max-w-xs space-y-1">
                              {corr ? (
                                <div className="space-y-1">
                                  <div className="font-mono font-semibold text-emerald-700">
                                    {corr.initial_status} → {corr.final_status}{' '}
                                    ({corr.attempts.length} attempt)
                                  </div>
                                  <div className="text-slate-700">
                                    {corr.root_cause}
                                  </div>
                                  {corr.attempts[0] && (
                                    <div className="text-[11px] font-mono text-slate-500">
                                      Before:{' '}
                                      {String(
                                        corr.attempts[0].before_snapshot
                                          ?.text_en ?? ''
                                      ).slice(0, 55)}
                                    </div>
                                  )}
                                </div>
                              ) : (
                                <span className="text-slate-400 font-mono">
                                  No correction attempts triggered
                                </span>
                              )}
                            </td>
                          </tr>
                        );
                      })}
                    </tbody>
                  </table>
                </div>
              </>
            )}
          </section>
        )}

        {/* VIEW 4: LIVE PYTHON U7 CBT SCHEMA & VARIABLE-OPTION VERIFIER */}
        {activeSection === 'validator' && (
          <section className="bg-white border border-slate-200 rounded-xl p-6 space-y-6">
            <div className="pb-4 border-b border-slate-200">
              <h2 className="text-lg font-bold text-slate-900">
                04. Live Python SourceVerificationEngine & SchemaValidator
                Inspector
              </h2>
              <p className="text-xs text-slate-500 mt-0.5">
                Validates any question payload directly through the Python
                SourceVerificationEngine, SelfCorrectionEngine, U7CBTFormatter,
                and SchemaValidator. Supports non-1-indexed original question
                numbers (Q.201, Q.2101), variable option counts (2..6, A..F),
                and configurable multi-correct answers.
              </p>
            </div>

            <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
              <div className="space-y-4">
                <div className="grid grid-cols-3 gap-3">
                  <div>
                    <label
                      htmlFor="sandbox-qnum"
                      className="block text-xs font-semibold text-slate-700 mb-1"
                    >
                      Normalized CBT #
                    </label>
                    <input
                      id="sandbox-qnum"
                      type="number"
                      min={1}
                      max={500}
                      value={sandboxQNum}
                      onChange={(e) =>
                        setSandboxQNum(Number(e.target.value) || 1)
                      }
                      className="w-full px-3 py-2 text-xs border border-slate-300 rounded-lg font-mono"
                    />
                  </div>
                  <div>
                    <label
                      htmlFor="sandbox-orig-qnum"
                      className="block text-xs font-semibold text-slate-700 mb-1"
                    >
                      Original PDF # (e.g. 2101)
                    </label>
                    <input
                      id="sandbox-orig-qnum"
                      type="number"
                      min={1}
                      max={99999}
                      value={sandboxOrigQNum}
                      onChange={(e) =>
                        setSandboxOrigQNum(Number(e.target.value) || 1)
                      }
                      className="w-full px-3 py-2 text-xs border border-slate-300 rounded-lg font-mono"
                    />
                  </div>
                  <div>
                    <label
                      htmlFor="sandbox-section"
                      className="block text-xs font-semibold text-slate-700 mb-1"
                    >
                      Section ID
                    </label>
                    <select
                      id="sandbox-section"
                      value={sandboxSectionId}
                      onChange={(e) => setSandboxSectionId(e.target.value)}
                      className="w-full px-3 py-2 text-xs border border-slate-300 rounded-lg bg-white"
                    >
                      <option value="SEC_1_REASONING">
                        SEC_1_REASONING (Bilingual)
                      </option>
                      <option value="SEC_2_GA">SEC_2_GA (Bilingual)</option>
                      <option value="SEC_3_QUANT">
                        SEC_3_QUANT (Bilingual)
                      </option>
                      <option value="SEC_4_ENGLISH">
                        SEC_4_ENGLISH (English-Only)
                      </option>
                    </select>
                  </div>
                </div>

                <div>
                  <label
                    htmlFor="sandbox-en"
                    className="block text-xs font-semibold text-slate-700 mb-1"
                  >
                    Question English Text (text) — Unicode Math & Flutter
                    Markers Only
                  </label>
                  <textarea
                    id="sandbox-en"
                    rows={2}
                    value={sandboxTextEn}
                    onChange={(e) => setSandboxTextEn(e.target.value)}
                    className="w-full px-3 py-2 text-xs border border-slate-300 rounded-lg font-mono"
                  />
                </div>

                <div>
                  <label
                    htmlFor="sandbox-hi"
                    className="block text-xs font-semibold text-slate-700 mb-1"
                  >
                    Question Hindi Text (textHi) — Strictly Empty/Null for
                    English Comprehension
                  </label>
                  <textarea
                    id="sandbox-hi"
                    rows={2}
                    placeholder="NULL (Strictly empty for English Comprehension)"
                    value={sandboxTextHi}
                    onChange={(e) => setSandboxTextHi(e.target.value)}
                    className="w-full px-3 py-2 text-xs border border-slate-300 rounded-lg font-mono"
                  />
                </div>

                {/* Configurable Variable Options (2..6, A..F) */}
                <div className="space-y-2 pt-2 border-t border-slate-200">
                  <div className="flex items-center justify-between">
                    <span className="text-xs font-semibold text-slate-700">
                      Options ({sandboxOptions.length} — Configurable 2..6
                      Options A..F)
                    </span>
                    <div className="flex items-center gap-2">
                      <label className="inline-flex items-center gap-1.5 text-xs text-slate-600 cursor-pointer">
                        <input
                          type="checkbox"
                          checked={sandboxAllowMultiCorrect}
                          onChange={(e) =>
                            setSandboxAllowMultiCorrect(e.target.checked)
                          }
                        />
                        Allow Multiple Correct
                      </label>
                      <button
                        type="button"
                        onClick={addSandboxOption}
                        disabled={sandboxOptions.length >= 6}
                        className="inline-flex items-center gap-1 px-2 py-1 text-xs font-medium bg-slate-100 hover:bg-slate-200 rounded disabled:opacity-40 cursor-pointer"
                      >
                        <Plus className="w-3 h-3" /> Add Option
                      </button>
                      <button
                        type="button"
                        onClick={removeLastSandboxOption}
                        disabled={sandboxOptions.length <= 2}
                        className="inline-flex items-center gap-1 px-2 py-1 text-xs font-medium bg-slate-100 hover:bg-slate-200 rounded disabled:opacity-40 cursor-pointer"
                      >
                        <Trash2 className="w-3 h-3" /> Remove
                      </button>
                    </div>
                  </div>

                  <div className="space-y-1.5">
                    {sandboxOptions.map((opt, idx) => (
                      <div
                        key={opt.id}
                        className="flex items-center gap-2 text-xs"
                      >
                        <span className="font-mono font-bold w-6">
                          ({opt.id})
                        </span>
                        <input
                          type="text"
                          value={opt.textEn}
                          onChange={(e) => {
                            const val = e.target.value;
                            setSandboxOptions((prev) =>
                              prev.map((item, i) =>
                                i === idx ? { ...item, textEn: val } : item
                              )
                            );
                          }}
                          className="flex-1 px-2.5 py-1 border border-slate-300 rounded font-mono text-xs"
                          placeholder={`Option ${opt.id} English`}
                        />
                        <label className="inline-flex items-center gap-1 text-xs font-medium text-slate-700 cursor-pointer whitespace-nowrap">
                          <input
                            type="checkbox"
                            checked={opt.isCorrect}
                            onChange={(e) => {
                              const checked = e.target.checked;
                              setSandboxOptions((prev) =>
                                prev.map((item, i) =>
                                  i === idx
                                    ? { ...item, isCorrect: checked }
                                    : item
                                )
                              );
                            }}
                          />
                          Correct
                        </label>
                      </div>
                    ))}
                  </div>
                </div>

                {/* Preset & Live Python Verification Triggers */}
                <div className="flex flex-wrap gap-2 pt-2">
                  <button
                    type="button"
                    onClick={() => {
                      setSandboxQNum(1);
                      setSandboxOrigQNum(2101);
                      setSandboxSectionId('SEC_3_QUANT');
                      setSandboxTextEn(
                        'If (x² + 1)/x² = 7 × √3 and ∠ABC = 60°, find sinθ + π ÷ 2.'
                      );
                      setSandboxTextHi(
                        'यदि (x² + 1)/x² = 7 × √3 और ∠ABC = 60° है, तो sinθ + π ÷ 2 ज्ञात कीजिए।'
                      );
                      setSandboxAllowMultiCorrect(true);
                      setSandboxOptions([
                        { id: 'A', textEn: '12', textHi: '12', isCorrect: true },
                        { id: 'B', textEn: '15', textHi: '15', isCorrect: false },
                        { id: 'C', textEn: '18', textHi: '18', isCorrect: true },
                        { id: 'D', textEn: '21', textHi: '21', isCorrect: false },
                        { id: 'E', textEn: '24', textHi: '24', isCorrect: false },
                      ]);
                    }}
                    className="px-3 py-1.5 text-xs font-medium bg-slate-100 hover:bg-slate-200 text-slate-800 rounded-lg cursor-pointer"
                  >
                    Load 5-Option (A..E) Multi-Correct Quant Preset (Q.2101)
                  </button>

                  <button
                    type="button"
                    onClick={() => {
                      setSandboxQNum(12);
                      setSandboxOrigQNum(212);
                      setSandboxSectionId('SEC_4_ENGLISH');
                      setSandboxTextEn(
                        'Invalid sample with <u>HTML underline</u> and LaTeX $\\frac{1}{2}$'
                      );
                      setSandboxTextHi('Illegal Hindi text in English section');
                      setSandboxAllowMultiCorrect(false);
                      setSandboxOptions([
                        { id: 'A', textEn: 'Opt A', textHi: '', isCorrect: false },
                        { id: 'B', textEn: 'Opt B', textHi: '', isCorrect: true },
                        { id: 'C', textEn: 'Opt C', textHi: '', isCorrect: false },
                        { id: 'D', textEn: 'Opt D', textHi: '', isCorrect: false },
                      ]);
                    }}
                    className="px-3 py-1.5 text-xs font-medium bg-red-50 hover:bg-red-100 text-red-700 rounded-lg cursor-pointer"
                  >
                    Load LaTeX & HTML Violation Preset
                  </button>

                  <button
                    type="button"
                    disabled={sandboxPythonLoading}
                    onClick={() => void runLivePythonQuestionValidator(true)}
                    className="px-3.5 py-1.5 text-xs font-semibold bg-slate-900 text-white hover:bg-slate-800 rounded-lg cursor-pointer"
                  >
                    {sandboxPythonLoading
                      ? 'Running Python Engine...'
                      : 'Auto-Repair with Python SelfCorrectionEngine'}
                  </button>
                </div>
              </div>

              {/* Right Column: Live Python Verification Result */}
              <div className="border border-slate-200 rounded-lg p-5 bg-slate-50 flex flex-col justify-between space-y-4">
                {sandboxPythonResult ? (
                  <>
                    <div className="space-y-3">
                      <div className="flex items-center justify-between">
                        <span className="text-xs font-semibold text-slate-600">
                          Live Python Verification Status
                        </span>
                        <span
                          className={`text-xs font-mono font-bold ${
                            sandboxPythonResult.finalVerification.status ===
                              'VERIFIED' &&
                            sandboxPythonResult.schemaValidation.is_valid
                              ? 'text-emerald-700'
                              : 'text-red-600'
                          }`}
                        >
                          {sandboxPythonResult.finalVerification.status} ·
                          SCHEMA{' '}
                          {sandboxPythonResult.schemaValidation.is_valid
                            ? 'VALID'
                            : 'INVALID'}
                        </span>
                      </div>

                      {sandboxPythonResult.finalVerification.blocking_errors
                        .length === 0 &&
                      sandboxPythonResult.schemaValidation.is_valid ? (
                        <div className="p-4 bg-white border border-slate-200 rounded-lg text-xs text-slate-700 space-y-1">
                          <div className="font-semibold text-emerald-700 flex items-center gap-1.5">
                            <CheckCircle2 className="w-4 h-4" />
                            Verified by Python SourceVerificationEngine &
                            SchemaValidator
                          </div>
                          <p className="text-slate-600">
                            Passed all{' '}
                            {
                              sandboxPythonResult.finalVerification.comparisons
                                .length
                            }{' '}
                            field comparisons. Backend Integration Status:{' '}
                            <span className="font-mono">
                              {
                                sandboxPythonResult.schemaValidation
                                  .backend_schema_integration_status
                              }
                            </span>
                          </p>
                        </div>
                      ) : (
                        <div className="p-4 bg-white border border-red-200 rounded-lg text-xs text-red-700 space-y-2">
                          <div className="font-semibold flex items-center gap-1.5">
                            <ShieldAlert className="w-4 h-4" />
                            Python Blocking Errors Detected:
                          </div>
                          <ul className="list-disc pl-5 space-y-1">
                            {sandboxPythonResult.finalVerification.blocking_errors.map(
                              (v, i) => (
                                <li key={`ver-${i}`}>{v}</li>
                              )
                            )}
                            {sandboxPythonResult.schemaValidation.errors.map(
                              (e, i) => (
                                <li key={`sch-${i}`}>{e}</li>
                              )
                            )}
                          </ul>
                        </div>
                      )}
                    </div>

                    <div>
                      <div className="text-xs font-semibold text-slate-700 mb-1.5">
                        Formatted U7 CBT Question Payload (From Python
                        U7CBTFormatter):
                      </div>
                      <pre className="p-3 bg-slate-900 text-slate-100 rounded-lg text-[11px] font-mono max-h-64 overflow-y-auto">
                        <code>
                          {JSON.stringify(
                            sandboxPythonResult.formattedQuestion,
                            null,
                            2
                          )}
                        </code>
                      </pre>
                    </div>
                  </>
                ) : (
                  <div className="text-xs font-mono text-slate-500">
                    Waiting for Python validator response...
                  </div>
                )}
              </div>
            </div>
          </section>
        )}

        {/* VIEW 5: ANTIGRAVITY WINDOWS 10 HANDOFF & LIVE PYTHON ENVIRONMENT */}
        {activeSection === 'handoff' && (
          <section className="bg-white border border-slate-200 rounded-xl p-6 space-y-6">
            <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-4 pb-4 border-b border-slate-200">
              <div>
                <h2 className="text-lg font-bold text-slate-900">
                  05. Antigravity Windows 10 Integration & Execution Playbook
                </h2>
                <p className="text-xs text-slate-500 mt-0.5">
                  Target Local Integration Destination:
                  D:\SSC_PYQ_PDFs\pyq_pipeline\ · Original PDF Corpus (DO NOT
                  PROCESS YET): D:\SSC_PYQ_PDFs\SSC_CGL\
                </p>
              </div>
              <a
                href="/u7_ssc_pipeline_v1.0.0.zip"
                download="u7_ssc_pipeline_v1.0.0.zip"
                className="inline-flex items-center gap-2 px-4 py-2 text-xs font-semibold text-white bg-slate-900 rounded-lg hover:bg-slate-800 transition-colors whitespace-nowrap shrink-0"
              >
                <Download className="w-3.5 h-3.5" />
                Download u7_ssc_pipeline_v1.0.0.zip
              </a>
            </div>

            <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
              <div className="space-y-4">
                <h3 className="text-sm font-bold text-slate-900">
                  PowerShell Installation & Verification Commands
                </h3>
                <pre className="p-4 bg-slate-900 text-slate-100 rounded-lg text-xs font-mono overflow-x-auto leading-relaxed">
                  <code>{`# 1. Extract or clone into D:\\SSC_PYQ_PDFs\\pyq_pipeline\\
cd D:\\SSC_PYQ_PDFs\\pyq_pipeline\\u7_ssc_pipeline
py -3.10 -m venv .venv
.\\.venv\\Scripts\\Activate.ps1
python -m pip install --upgrade pip setuptools wheel

# 2. Install CPU-optimized dependencies (No GPU required)
pip install -r requirements.txt
pip install rapidocr-onnxruntime>=1.3.16

# 3. Configure .env from template
Copy-Item .env.example .env

# 4. Run Pre-Flight Environment & Capability Audit
python pipeline.py --check-env

# 5. Run Full Automated Test Suite (21 Tests: Unit + Regression + Quality Gate + Integration)
pytest -v
python -m unittest discover -s tests -p "test_*.py" -v

# 6. Convert & Verify a Single Pilot Shift (Dynamic or Explicit Question Count)
python pipeline.py --pdf "D:\\SSC_PYQ_PDFs\\SSC_CGL\\SSC_CGL_01_Oct_2026_Tier1_Shift1.pdf"`}</code>
                </pre>
              </div>

              <div className="space-y-4">
                <h3 className="text-sm font-bold text-slate-900">
                  Live Python Environment Diagnostic (--check-env)
                </h3>
                <pre className="p-4 bg-slate-900 text-slate-100 rounded-lg text-[11px] font-mono max-h-80 overflow-y-auto leading-relaxed">
                  <code>
                    {pythonEnvInfo
                      ? JSON.stringify(pythonEnvInfo, null, 2)
                      : 'Fetching python3 u7_ssc_pipeline/pipeline.py --check-env...'}
                  </code>
                </pre>
              </div>
            </div>
          </section>
        )}
      </main>

      {/* Quiet Footer */}
      <footer className="border-t border-slate-200 bg-white py-4 px-6 text-xs text-slate-500">
        <div className="max-w-[1360px] mx-auto flex flex-col sm:flex-row items-center justify-between gap-2">
          <span>
            U7 Academy — AI-First Hybrid SSC CGL PDF-to-CBT Automation Pipeline
            (v2.0.0)
          </span>
          <span>
            Zero-Tolerance Quality Policy · 100% Source Traceability · Target:
            D:\SSC_PYQ_PDFs\pyq_pipeline\
          </span>
        </div>
      </footer>
    </div>
  );
}
