/**
 * Pure Verification & Codebase Audit Rules (`src/utils/pipelineRules.ts`)
 * Decoupled TypeScript logic for the U7 Academy SSC CGL PDF-to-CBT Pipeline Verification
 * & Codebase Explorer interface, unit-tested via `node:test`.
 */

export type VerificationStatus =
  | 'VERIFIED'
  | 'MISMATCH'
  | 'NEEDS_REVIEW'
  | 'MISSING'
  | 'DUPLICATE'
  | 'FAILED';

export type ShiftPublishStatus = 'READY' | 'BLOCKED';

export interface PipelineModuleDescriptor {
  path: string;
  category:
    | 'root'
    | 'core'
    | 'ai'
    | 'models'
    | 'formatters'
    | 'database'
    | 'reporting'
    | 'scripts'
    | 'tests'
    | 'docs';
  title: string;
  responsibility: string;
  keyExports: string[];
  codePreview: string;
}

export interface QualityLayerSummary {
  layerNumber: number;
  layerName: string;
  passed: boolean;
  status: VerificationStatus;
  ruleSummary: string;
  blockingCondition: string;
}

export interface PilotQuestionAuditItem {
  questionNumber: number;
  sectionId: 'SEC_1_REASONING' | 'SEC_2_GA' | 'SEC_3_QUANT' | 'SEC_4_ENGLISH';
  sectionName: string;
  sourcePage: number;
  bbox: string;
  extractionMethod: string;
  initialStatus: VerificationStatus;
  postCorrectionStatus: VerificationStatus;
  errorCategory: string | null;
  rawSourceText: string;
  cbtTextEn: string;
  cbtTextHi: string | null;
  answerOption: 'A' | 'B' | 'C' | 'D';
  answerSource: string;
  correctionNotes: string;
}

export function evaluateShiftPublishGate(
  expectedTotal: number,
  statuses: VerificationStatus[]
): {
  publishStatus: ShiftPublishStatus;
  counts: Record<VerificationStatus, number>;
  blockingCount: number;
  coveragePercent: number;
} {
  const counts: Record<VerificationStatus, number> = {
    VERIFIED: 0,
    MISMATCH: 0,
    NEEDS_REVIEW: 0,
    MISSING: Math.max(0, expectedTotal - statuses.length),
    DUPLICATE: 0,
    FAILED: 0,
  };

  for (const st of statuses) {
    counts[st] = (counts[st] ?? 0) + 1;
  }

  const blockingCount =
    counts.MISMATCH +
    counts.NEEDS_REVIEW +
    counts.MISSING +
    counts.DUPLICATE +
    counts.FAILED;

  const isReady =
    statuses.length === expectedTotal &&
    counts.VERIFIED === expectedTotal &&
    blockingCount === 0;

  return {
    publishStatus: isReady ? 'READY' : 'BLOCKED',
    counts,
    blockingCount,
    coveragePercent:
      expectedTotal > 0
        ? Math.round((statuses.length / expectedTotal) * 1000) / 10
        : 0,
  };
}

export function validateCbtGovernanceSample(sample: {
  questionNumber: number;
  sectionId: string;
  textEn: string;
  textHi: string | null;
  options: Array<{ id: string; textEn: string; textHi: string | null; isCorrect: boolean }>;
}): { valid: boolean; violations: string[] } {
  const violations: string[] = [];
  const latexRegex = /\\(?:frac|sqrt|times|div|alpha|beta|theta|pi|angle|triangle|cong)\b|\$/;
  const htmlTagRegex = /<\/?(?:u|b|i|s|strike)\b[^>]*>/i;

  if (!sample.textEn.trim()) {
    violations.push('Question English text cannot be empty.');
  }
  if (sample.textEn.length > 20000) {
    violations.push('Question text exceeds 20,000 character limit.');
  }
  if (latexRegex.test(sample.textEn) || (sample.textHi && latexRegex.test(sample.textHi))) {
    violations.push('Zero-LaTeX violation: LaTeX mathematical markup detected.');
  }
  if (htmlTagRegex.test(sample.textEn) || (sample.textHi && htmlTagRegex.test(sample.textHi))) {
    violations.push('Flutter formatting violation: HTML tag (e.g. <u>) detected.');
  }

  const isEnglishSection =
    sample.sectionId === 'SEC_4_ENGLISH' ||
    (sample.questionNumber >= 76 && sample.questionNumber <= 100);

  if (isEnglishSection) {
    if (sample.textHi !== null) {
      violations.push('Section 4 (Q76-Q100) governance violation: textHi must be strictly null.');
    }
    for (const opt of sample.options) {
      if (opt.textHi !== null) {
        violations.push(`Option ${opt.id} governance violation: textHi must be strictly null in Section 4.`);
      }
    }
  } else if (sample.textHi && sample.textHi.trim() === sample.textEn.trim()) {
    violations.push('Bilingual violation: English text was silently copied into textHi.');
  }

  if (sample.options.length !== 4) {
    violations.push(`Expected 4 options (A, B, C, D), found ${sample.options.length}.`);
  }

  const correctCount = sample.options.filter((o) => o.isCorrect).length;
  if (correctCount !== 1) {
    violations.push(`Expected 1 correct option, found ${correctCount}.`);
  }

  return {
    valid: violations.length === 0,
    violations,
  };
}

export function filterModulesByQuery(
  modules: PipelineModuleDescriptor[],
  category: string,
  searchQuery: string
): PipelineModuleDescriptor[] {
  const q = searchQuery.trim().toLowerCase();
  return modules.filter((m) => {
    const matchesCat = category === 'all' || m.category === category;
    if (!matchesCat) return false;
    if (!q) return true;
    return (
      m.path.toLowerCase().includes(q) ||
      m.title.toLowerCase().includes(q) ||
      m.responsibility.toLowerCase().includes(q) ||
      m.keyExports.some((e) => e.toLowerCase().includes(q))
    );
  });
}
