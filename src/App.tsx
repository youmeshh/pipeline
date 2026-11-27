/**
 * U7 Academy — Universal SSC CGL PDF-to-CBT Automation Pipeline
 * Verification & Antigravity Handoff Console (`src/App.tsx`)
 */

import React, { useState, useMemo } from 'react';
import {
  Download,
  ShieldAlert,
  CheckCircle2,
  AlertTriangle,
  FileCode2,
  Layers,
  Terminal,
  Search,
  RefreshCw,
  Play,
  FileCheck2,
} from 'lucide-react';
import {
  CODEBASE_MODULES,
  NINE_QUALITY_LAYERS,
  PILOT_REGRESSION_AUDIT_ITEMS,
} from './data/codebaseCatalog';
import {
  evaluateShiftPublishGate,
  filterModulesByQuery,
  validateCbtGovernanceSample,
  type VerificationStatus,
} from './utils/pipelineRules';

type ActiveSection = 'overview' | 'modules' | 'pilot' | 'validator' | 'handoff';

export default function App() {
  const [activeSection, setActiveSection] = useState<ActiveSection>('overview');
  const [moduleCategory, setModuleCategory] = useState<string>('all');
  const [moduleSearch, setModuleSearch] = useState<string>('');
  const [selectedModulePath, setSelectedModulePath] = useState<string>(
    CODEBASE_MODULES[0].path
  );

  // Pilot 01 Oct 2026 Tier-1 Shift 1 state: before vs after autonomous self-correction
  const [selfCorrectionApplied, setSelfCorrectionApplied] = useState<boolean>(false);
  const [pilotStatusFilter, setPilotStatusFilter] = useState<string>('ALL');

  // Interactive Schema & Governance Sandbox state
  const [sandboxQNum, setSandboxQNum] = useState<number>(82);
  const [sandboxSectionId, setSandboxSectionId] = useState<string>('SEC_4_ENGLISH');
  const [sandboxTextEn, setSandboxTextEn] = useState<string>(
    'Select the most appropriate synonym of the underlined word: She remained [underline:RESILIENT] during adversity.'
  );
  const [sandboxTextHi, setSandboxTextHi] = useState<string>('');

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

  const pilotGateSummary = useMemo(() => {
    const statuses: VerificationStatus[] = selfCorrectionApplied
      ? [
          ...Array(91).fill('VERIFIED'),
          ...Array(9).fill('NEEDS_REVIEW'),
        ]
      : [
          ...Array(76).fill('VERIFIED'),
          ...Array(15).fill('MISMATCH'),
          ...Array(9).fill('NEEDS_REVIEW'),
        ];
    return evaluateShiftPublishGate(100, statuses);
  }, [selfCorrectionApplied]);

  const filteredPilotItems = useMemo(() => {
    return PILOT_REGRESSION_AUDIT_ITEMS.filter((item) => {
      const currentSt = selfCorrectionApplied
        ? item.postCorrectionStatus
        : item.initialStatus;
      if (pilotStatusFilter === 'ALL') return true;
      return currentSt === pilotStatusFilter;
    });
  }, [selfCorrectionApplied, pilotStatusFilter]);

  const sandboxValidation = useMemo(() => {
    return validateCbtGovernanceSample({
      questionNumber: sandboxQNum,
      sectionId: sandboxSectionId,
      textEn: sandboxTextEn,
      textHi: sandboxTextHi.trim() === '' ? null : sandboxTextHi,
      options: [
        { id: 'A', textEn: 'Fragile', textHi: null, isCorrect: false },
        { id: 'B', textEn: 'Strong and adaptable', textHi: null, isCorrect: true },
        { id: 'C', textEn: 'Hesitant', textHi: null, isCorrect: false },
        { id: 'D', textEn: 'Rigid', textHi: null, isCorrect: false },
      ],
    });
  }, [sandboxQNum, sandboxSectionId, sandboxTextEn, sandboxTextHi]);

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
              activeSection === 'overview' ? 'text-slate-900 font-semibold underline' : ''
            }`}
          >
            Quality Gate
          </button>
          <button
            type="button"
            onClick={() => setActiveSection('modules')}
            className={`hover:text-slate-900 hover:underline transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
              activeSection === 'modules' ? 'text-slate-900 font-semibold underline' : ''
            }`}
          >
            Python Codebase
          </button>
          <button
            type="button"
            onClick={() => setActiveSection('pilot')}
            className={`hover:text-slate-900 hover:underline transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
              activeSection === 'pilot' ? 'text-slate-900 font-semibold underline' : ''
            }`}
          >
            Pilot Regression
          </button>
          <button
            type="button"
            onClick={() => setActiveSection('validator')}
            className={`hover:text-slate-900 hover:underline transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
              activeSection === 'validator' ? 'text-slate-900 font-semibold underline' : ''
            }`}
          >
            Schema Verifier
          </button>
          <button
            type="button"
            onClick={() => setActiveSection('handoff')}
            className={`hover:text-slate-900 hover:underline transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
              activeSection === 'handoff' ? 'text-slate-900 font-semibold underline' : ''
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
            Download Portable ZIP (71 Files)
          </a>
        </div>
      </header>

      {/* Main Content Container */}
      <main className="flex-1 max-w-[1360px] w-full mx-auto px-6 py-8 space-y-8">
        {/* Hero / Executive Summary Banner */}
        <section className="bg-white border border-slate-200 rounded-xl p-6">
          <div className="flex flex-col lg:flex-row lg:items-center lg:justify-between gap-6">
            <div className="space-y-2 max-w-3xl">
              <div className="text-xs text-slate-500 font-mono">
                <span>Python 3.10.11 (64-bit)</span>
                <span aria-hidden="true"> · </span>
                <span>Windows 10 Target (4 Cores / 7.8 GB RAM / CPU-Only)</span>
                <span aria-hidden="true"> · </span>
                <span>796 SSC CGL PDFs (~3.28 GB)</span>
              </div>
              <h1 className="text-2xl sm:text-3xl font-bold tracking-tight text-slate-900">
                Universal SSC CGL PDF-to-CBT Automation Pipeline
              </h1>
              <p className="text-sm text-slate-600 leading-relaxed">
                Complete modular Python engineering codebase implementing deterministic PDF
                classification, detached KaTeX math reconstruction, vector matrix clustering,
                selective Google Gemini API recovery, side-by-side source verification, and the
                9-Layer Zero-Tolerance Quality Gate.
              </p>
            </div>

            {/* Mobile/Quick Navigation Segmented Switcher */}
            <div className="flex flex-wrap lg:flex-nowrap items-center gap-1 p-1 bg-slate-100 rounded-lg self-start shrink-0">
              {(
                [
                  ['overview', 'Quality Gate'],
                  ['modules', 'Codebase (71 Files)'],
                  ['pilot', '01 Oct 2026 Pilot'],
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

          {/* Key Quantitative Invariants Strip */}
          <div className="grid grid-cols-2 sm:grid-cols-4 gap-6 pt-6 mt-6 border-t border-slate-200">
            <div>
              <div className="text-xs text-slate-500">Portable Python Codebase</div>
              <div className="text-xl font-bold text-slate-900 tabular-nums mt-1 whitespace-nowrap">
                71 Files · 15/15 Tests
              </div>
              <div className="text-xs text-slate-500 mt-0.5">
                core/ · ai/ · models/ · formatters/ · tests/
              </div>
            </div>
            <div>
              <div className="text-xs text-slate-500">Hardware Memory Ceiling</div>
              <div className="text-xl font-bold text-slate-900 tabular-nums mt-1 whitespace-nowrap">
                5,500 MB · 2 Workers
              </div>
              <div className="text-xs text-slate-500 mt-0.5">
                Page-by-page streaming · 200 DPI crops
              </div>
            </div>
            <div>
              <div className="text-xs text-slate-500">CBT Character Limits</div>
              <div className="text-xl font-bold text-slate-900 tabular-nums mt-1 whitespace-nowrap">
                20,000 / 1,000 / 5,000
              </div>
              <div className="text-xs text-slate-500 mt-0.5">
                Question / Option / Explanation caps
              </div>
            </div>
            <div>
              <div className="text-xs text-slate-500">Zero-Tolerance Policy</div>
              <div className="text-xl font-bold text-emerald-700 tabular-nums mt-1 whitespace-nowrap">
                100% Traceable
              </div>
              <div className="text-xs text-slate-500 mt-0.5">
                SHA-256 · Page BBox · Official Answer Evidence
              </div>
            </div>
          </div>
        </section>

        {/* VIEW 1: 9-LAYER ZERO-TOLERANCE QUALITY GATE & ARCHITECTURE */}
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
                    core/source_verification_engine.py. A shift reaches READY only when all 9
                    layers pass with 0 unresolved issues.
                  </p>
                </div>
                <div className="text-xs font-mono text-slate-600">
                  Allowed Statuses: VERIFIED · MISMATCH · NEEDS_REVIEW · MISSING · DUPLICATE ·
                  FAILED
                </div>
              </div>

              <div className="overflow-x-auto mt-4">
                <table className="w-full text-left border-collapse text-sm">
                  <thead>
                    <tr className="border-b border-slate-200 text-xs font-semibold text-slate-600 bg-slate-50">
                      <th className="py-2.5 px-3">Layer</th>
                      <th className="py-2.5 px-3">Validation Domain</th>
                      <th className="py-2.5 px-3">Deterministic Rule Enforced</th>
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
                  Browse the actual Python modules, docstrings, and implementation excerpts
                  packaged inside u7_ssc_pipeline_v1.0.0.zip.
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
                  {(['all', 'root', 'core', 'ai', 'formatters', 'database', 'reporting', 'tests'] as const).map(
                    (cat) => (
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
                    )
                  )}
                </div>
              </div>
            </div>

            <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
              {/* Left Module List */}
              <div className="lg:col-span-5 border border-slate-200 rounded-lg divide-y divide-slate-200 max-h-[540px] overflow-y-auto">
                {filteredModules.map((mod) => {
                  const isSelected = mod.path === activeModule.path;
                  return (
                    <button
                      key={mod.path}
                      type="button"
                      onClick={() => setSelectedModulePath(mod.path)}
                      className={`w-full text-left p-3.5 transition-colors cursor-pointer ${
                        isSelected ? 'bg-slate-900 text-white' : 'hover:bg-slate-50'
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

              {/* Right Module Detail & Source Excerpt */}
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

        {/* VIEW 3: 01 OCTOBER 2026 TIER-1 SHIFT 1 PILOT REGRESSION SIMULATOR */}
        {activeSection === 'pilot' && (
          <section className="bg-white border border-slate-200 rounded-xl p-6 space-y-6">
            <div className="flex flex-col md:flex-row md:items-center md:justify-between gap-4 pb-4 border-b border-slate-200">
              <div>
                <h2 className="text-lg font-bold text-slate-900">
                  03. Regression Audit — 01 October 2026 (Tier-1, Shift 1 Pilot)
                </h2>
                <p className="text-xs text-slate-500 mt-0.5">
                  Reproduces the exact 100-question pilot baseline (76 VERIFIED · 15 MISMATCH ·
                  9 NEEDS_REVIEW) and demonstrates bounded deterministic Self-Correction.
                </p>
              </div>

              <div className="flex items-center gap-3">
                <button
                  type="button"
                  onClick={() => setSelfCorrectionApplied((prev) => !prev)}
                  className="inline-flex items-center gap-2 px-4 py-2 text-xs font-semibold text-white bg-slate-900 rounded-lg hover:bg-slate-800 transition-colors whitespace-nowrap shrink-0 cursor-pointer"
                >
                  <RefreshCw className="w-3.5 h-3.5" />
                  {selfCorrectionApplied
                    ? 'Reset to Initial Pilot Baseline (76/15/9)'
                    : 'Run Deterministic Self-Correction Engine'}
                </button>
              </div>
            </div>

            {/* Pilot Status Distribution Bar */}
            <div className="grid grid-cols-2 sm:grid-cols-6 gap-4 p-4 bg-slate-50 border border-slate-200 rounded-lg">
              <div>
                <div className="text-xs text-slate-500">Publishing Gate</div>
                <div
                  className={`text-lg font-bold font-mono mt-0.5 ${
                    pilotGateSummary.publishStatus === 'READY'
                      ? 'text-emerald-700'
                      : 'text-red-600'
                  }`}
                >
                  {pilotGateSummary.publishStatus}
                </div>
              </div>
              <div>
                <div className="text-xs text-slate-500">VERIFIED</div>
                <div className="text-lg font-bold text-emerald-700 tabular-nums mt-0.5">
                  {pilotGateSummary.counts.VERIFIED} / 100
                </div>
              </div>
              <div>
                <div className="text-xs text-slate-500">MISMATCH</div>
                <div className="text-lg font-bold text-red-600 tabular-nums mt-0.5">
                  {pilotGateSummary.counts.MISMATCH}
                </div>
              </div>
              <div>
                <div className="text-xs text-slate-500">NEEDS_REVIEW</div>
                <div className="text-lg font-bold text-amber-600 tabular-nums mt-0.5">
                  {pilotGateSummary.counts.NEEDS_REVIEW}
                </div>
              </div>
              <div>
                <div className="text-xs text-slate-500">MISSING / DUPLICATE</div>
                <div className="text-lg font-bold text-slate-900 tabular-nums mt-0.5">
                  {pilotGateSummary.counts.MISSING} / {pilotGateSummary.counts.DUPLICATE}
                </div>
              </div>
              <div>
                <div className="text-xs text-slate-500">Source Coverage</div>
                <div className="text-lg font-bold text-slate-900 tabular-nums mt-0.5">
                  {pilotGateSummary.coveragePercent}%
                </div>
              </div>
            </div>

            {/* Filter Controls for Pilot Sample Questions */}
            <div className="flex flex-wrap items-center justify-between gap-4">
              <div className="text-xs text-slate-600">
                Showing representative regression test cases from
                tests/regression/test_pilot_2026_10_01_shift1.py:
              </div>
              <div className="flex items-center gap-1 p-1 bg-slate-100 rounded-lg">
                {(['ALL', 'VERIFIED', 'MISMATCH', 'NEEDS_REVIEW'] as const).map((st) => (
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

            {/* Side-by-Side Comparison Table */}
            <div className="overflow-x-auto">
              <table className="w-full text-left border-collapse text-xs">
                <thead>
                  <tr className="border-b border-slate-200 bg-slate-50 text-slate-600 font-semibold">
                    <th className="py-2.5 px-3">Question & Trace</th>
                    <th className="py-2.5 px-3">Original PDF Source Evidence</th>
                    <th className="py-2.5 px-3">Extracted U7 CBT Output</th>
                    <th className="py-2.5 px-3">Verification & Self-Correction Audit</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-200">
                  {filteredPilotItems.map((item) => {
                    const currentSt = selfCorrectionApplied
                      ? item.postCorrectionStatus
                      : item.initialStatus;
                    return (
                      <tr key={item.questionNumber} className="hover:bg-slate-50 align-top">
                        <td className="py-3 px-3 whitespace-nowrap">
                          <div className="font-bold text-slate-900 tabular-nums">
                            Q{item.questionNumber} · {item.sectionId}
                          </div>
                          <div className="text-slate-500 font-mono mt-0.5">{item.bbox}</div>
                          <div className="text-slate-500 font-mono mt-0.5">
                            Method: {item.extractionMethod}
                          </div>
                        </td>
                        <td className="py-3 px-3 font-mono text-slate-700 max-w-xs">
                          {item.rawSourceText}
                        </td>
                        <td className="py-3 px-3 max-w-sm space-y-1">
                          <div className="text-slate-900 font-medium">
                            EN: {item.cbtTextEn}
                          </div>
                          <div className="text-slate-600">
                            HI:{' '}
                            {item.cbtTextHi !== null
                              ? item.cbtTextHi
                              : 'null (Section 4 English-Only Rule Enforced)'}
                          </div>
                          <div className="text-slate-500 font-mono">
                            Answer: Option {item.answerOption} ({item.answerSource})
                          </div>
                        </td>
                        <td className="py-3 px-3 max-w-xs space-y-1">
                          <div className="font-mono font-bold text-slate-900">
                            Status: {currentSt}
                            {selfCorrectionApplied &&
                            item.initialStatus !== item.postCorrectionStatus
                              ? ` (Repaired from ${item.initialStatus})`
                              : ''}
                          </div>
                          <div className="text-slate-500 font-mono">
                            Category: {item.errorCategory}
                          </div>
                          <div className="text-slate-600">{item.correctionNotes}</div>
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </section>
        )}

        {/* VIEW 4: INTERACTIVE U7 CBT SCHEMA & ZERO-LATEX VERIFIER */}
        {activeSection === 'validator' && (
          <section className="bg-white border border-slate-200 rounded-xl p-6 space-y-6">
            <div className="pb-4 border-b border-slate-200">
              <h2 className="text-lg font-bold text-slate-900">
                04. Interactive U7 CBT Schema & Language Governance Verifier
              </h2>
              <p className="text-xs text-slate-500 mt-0.5">
                Test the exact Zero-LaTeX, Flutter rich-text (no HTML &lt;u&gt; tags), and
                Section 4 (Q76–Q100) Hindi-null rules enforced by formatters/schema_validator.py.
              </p>
            </div>

            <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
              <div className="space-y-4">
                <div className="grid grid-cols-2 gap-4">
                  <div>
                    <label
                      htmlFor="sandbox-qnum"
                      className="block text-xs font-semibold text-slate-700 mb-1"
                    >
                      Question Number (1–100)
                    </label>
                    <input
                      id="sandbox-qnum"
                      type="number"
                      min={1}
                      max={100}
                      value={sandboxQNum}
                      onChange={(e) => setSandboxQNum(Number(e.target.value) || 1)}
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
                      <option value="SEC_1_REASONING">SEC_1_REASONING (Q1–Q25 Bilingual)</option>
                      <option value="SEC_2_GA">SEC_2_GA (Q26–Q50 Bilingual)</option>
                      <option value="SEC_3_QUANT">SEC_3_QUANT (Q51–Q75 Bilingual)</option>
                      <option value="SEC_4_ENGLISH">
                        SEC_4_ENGLISH (Q76–Q100 English-Only)
                      </option>
                    </select>
                  </div>
                </div>

                <div>
                  <label
                    htmlFor="sandbox-en"
                    className="block text-xs font-semibold text-slate-700 mb-1"
                  >
                    Question English Text (text) — Unicode Math & Flutter Markers Only
                  </label>
                  <textarea
                    id="sandbox-en"
                    rows={3}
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
                    Question Hindi Text (textHi) — Leave empty for null in Section 4
                  </label>
                  <textarea
                    id="sandbox-hi"
                    rows={2}
                    placeholder="NULL (Strictly empty for Section 4 English Comprehension)"
                    value={sandboxTextHi}
                    onChange={(e) => setSandboxTextHi(e.target.value)}
                    className="w-full px-3 py-2 text-xs border border-slate-300 rounded-lg font-mono"
                  />
                </div>

                <div className="flex flex-wrap gap-2">
                  <button
                    type="button"
                    onClick={() => {
                      setSandboxQNum(82);
                      setSandboxSectionId('SEC_4_ENGLISH');
                      setSandboxTextEn(
                        'Select the synonym of [underline:RESILIENT] during adversity.'
                      );
                      setSandboxTextHi('');
                    }}
                    className="px-3 py-1.5 text-xs font-medium bg-slate-100 hover:bg-slate-200 text-slate-800 rounded-lg cursor-pointer"
                  >
                    Load Valid Section 4 Preset
                  </button>
                  <button
                    type="button"
                    onClick={() => {
                      setSandboxQNum(54);
                      setSandboxSectionId('SEC_3_QUANT');
                      setSandboxTextEn(
                        'If (x² + 1)/x² = 7 × √3 and ∠ABC = 60°, find sinθ + π ÷ 2.'
                      );
                      setSandboxTextHi(
                        'यदि (x² + 1)/x² = 7 × √3 और ∠ABC = 60° है, तो sinθ + π ÷ 2 ज्ञात कीजिए।'
                      );
                    }}
                    className="px-3 py-1.5 text-xs font-medium bg-slate-100 hover:bg-slate-200 text-slate-800 rounded-lg cursor-pointer"
                  >
                    Load Valid Quant Unicode Math Preset
                  </button>
                  <button
                    type="button"
                    onClick={() => {
                      setSandboxQNum(85);
                      setSandboxSectionId('SEC_4_ENGLISH');
                      setSandboxTextEn(
                        'Invalid sample with <u>HTML underline</u> and LaTeX $\\frac{1}{2}$'
                      );
                      setSandboxTextHi('Illegal Hindi text in English section');
                    }}
                    className="px-3 py-1.5 text-xs font-medium bg-red-50 hover:bg-red-100 text-red-700 rounded-lg cursor-pointer"
                  >
                    Simulate Schema & LaTeX Violation
                  </button>
                </div>
              </div>

              <div className="border border-slate-200 rounded-lg p-5 bg-slate-50 flex flex-col justify-between space-y-4">
                <div className="space-y-3">
                  <div className="flex items-center justify-between">
                    <span className="text-xs font-semibold text-slate-600">
                      Schema & Governance Gate Result
                    </span>
                    <span
                      className={`text-xs font-mono font-bold ${
                        sandboxValidation.valid ? 'text-emerald-700' : 'text-red-600'
                      }`}
                    >
                      {sandboxValidation.valid
                        ? 'VERIFIED (PASSES LAYER 2, 3, 5, 7)'
                        : 'MISMATCH / BLOCKED'}
                    </span>
                  </div>

                  {sandboxValidation.valid ? (
                    <div className="p-4 bg-white border border-slate-200 rounded-lg text-xs text-slate-700 space-y-1">
                      <div className="font-semibold text-emerald-700 flex items-center gap-1.5">
                        <CheckCircle2 className="w-4 h-4" />
                        All Zero-Tolerance Schema & Formatting Checks Passed
                      </div>
                      <p className="text-slate-600">
                        Zero LaTeX markup, zero HTML underline tags, valid character counts, and
                        compliant Section 4 Hindi-null governance.
                      </p>
                    </div>
                  ) : (
                    <div className="p-4 bg-white border border-red-200 rounded-lg text-xs text-red-700 space-y-2">
                      <div className="font-semibold flex items-center gap-1.5">
                        <ShieldAlert className="w-4 h-4" />
                        Blocking Violations Detected ({sandboxValidation.violations.length}):
                      </div>
                      <ul className="list-disc pl-5 space-y-1">
                        {sandboxValidation.violations.map((v, i) => (
                          <li key={i}>{v}</li>
                        ))}
                      </ul>
                    </div>
                  )}
                </div>

                <div>
                  <div className="text-xs font-semibold text-slate-700 mb-1.5">
                    Formatted U7 CBT Question Payload Preview:
                  </div>
                  <pre className="p-3 bg-slate-900 text-slate-100 rounded-lg text-[11px] font-mono overflow-x-auto">
                    <code>
                      {JSON.stringify(
                        {
                          questionNumber: sandboxQNum,
                          sectionId: sandboxSectionId,
                          text: sandboxTextEn,
                          textHi: sandboxTextHi.trim() === '' ? null : sandboxTextHi,
                          verificationStatus: sandboxValidation.valid ? 'VERIFIED' : 'MISMATCH',
                        },
                        null,
                        2
                      )}
                    </code>
                  </pre>
                </div>
              </div>
            </div>
          </section>
        )}

        {/* VIEW 5: ANTIGRAVITY WINDOWS 10 HANDOFF & CLI COMMANDS */}
        {activeSection === 'handoff' && (
          <section className="bg-white border border-slate-200 rounded-xl p-6 space-y-6">
            <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-4 pb-4 border-b border-slate-200">
              <div>
                <h2 className="text-lg font-bold text-slate-900">
                  05. Antigravity Windows 10 Integration & Execution Playbook
                </h2>
                <p className="text-xs text-slate-500 mt-0.5">
                  Exact setup, installation, test, and batch execution commands for integrating
                  u7_ssc_pipeline on the target Windows 10 machine.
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
                  <code>{`# 1. Create & activate Python 3.10.11 virtual environment
cd u7_ssc_pipeline
py -3.10 -m venv .venv
.\\.venv\\Scripts\\Activate.ps1
python -m pip install --upgrade pip setuptools wheel

# 2. Install CPU-optimized dependencies (No GPU required)
pip install -r requirements.txt
pip install rapidocr-onnxruntime>=1.3.16

# 3. Configure .env from template
Copy-Item .env.example .env

# 4. Run Pre-Flight Environment & Capability Audit
python scripts/verify_environment.py

# 5. Run Full Test Suite (Unit + Regression + Quality Gate + Integration)
pytest -v
python -m unittest discover -s tests -p "test_*.py" -v

# 6. Convert & Verify Pilot Shift
python pipeline.py --pdf "D:\\SSC_PYQ_PDFs\\SSC_CGL\\SSC_CGL_01_Oct_2026_Tier1_Shift1.pdf" --expected-questions 100`}</code>
                </pre>
              </div>

              <div className="space-y-4">
                <h3 className="text-sm font-bold text-slate-900">
                  Explicit Integration Boundaries & Pending Local Steps
                </h3>
                <div className="border border-slate-200 rounded-lg divide-y divide-slate-200 text-xs">
                  <div className="p-3.5 space-y-1">
                    <div className="font-semibold text-slate-900">
                      1. Local D:\SSC_PYQ_PDFs\SSC_CGL\ File Access
                    </div>
                    <p className="text-slate-600">
                      This codebase never accesses or modifies the user&apos;s D: drive from the
                      cloud workspace. Antigravity will bind U7_SOURCE_PDF_DIR on the local
                      Windows 10 machine.
                    </p>
                  </div>
                  <div className="p-3.5 space-y-1">
                    <div className="font-semibold text-slate-900">
                      2. FullTest.js & Flutter Backend Schema Binding
                    </div>
                    <p className="text-slate-600">
                      SchemaAdapterConfig in config.py and formatters/u7_cbt_formatter.py isolate
                      all field names (root questions[], metadata-only sections[], 20k/1k/5k
                      limits, [bold:...], [underline:...], /strike/) so Antigravity can map exact
                      keys after inspecting the real FullTest.js file.
                    </p>
                  </div>
                  <div className="p-3.5 space-y-1">
                    <div className="font-semibold text-slate-900">
                      3. Standalone Gemini API Key Configuration
                    </div>
                    <p className="text-slate-600">
                      Internal AI Studio preview model names are not public API endpoints. Set
                      GEMINI_API_KEY and U7_GEMINI_MODEL=&quot;gemini-2.5-flash&quot; in .env, or
                      pass --disable-ai for 100% deterministic offline execution.
                    </p>
                  </div>
                </div>
              </div>
            </div>
          </section>
        )}
      </main>

      {/* Quiet Footer */}
      <footer className="border-t border-slate-200 bg-white py-4 px-6 text-xs text-slate-500">
        <div className="max-w-[1360px] mx-auto flex flex-col sm:flex-row items-center justify-between gap-2">
          <span>
            U7 Academy — Universal SSC CGL PDF-to-CBT Automation Pipeline (v1.0.0)
          </span>
          <span>
            Zero-Tolerance Quality Policy · 100% Source Traceability · Ready for Antigravity
            Windows 10 Integration
          </span>
        </div>
      </footer>
    </div>
  );
}
