/**
 * Pure Verification & Codebase Audit Rules (`src/utils/pipelineRules.ts`)
 * Upgraded to eliminate hardcoded 100-question, 25-question-per-section, and 4-option assumptions
 * (addressing Defects C & D), unit-tested via `node:test`.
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
  originalQuestionNumber?: number;
  originalNumberLabel?: string;
  sectionId: 'SEC_1_REASONING' | 'SEC_2_GA' | 'SEC_3_QUANT' | 'SEC_4_ENGLISH' | string;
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
  answerOption: string;
  answerSource: string;
  correctionNotes: string;
}

const VALID_OPTION_ID_SEQ = ['A', 'B', 'C', 'D', 'E', 'F'];

export function evaluateShiftPublishGate(
  expectedTotal: number | null | undefined,
  statuses: VerificationStatus[],
  explicitMissingCount = 0
): {
  publishStatus: ShiftPublishStatus;
  expectedTotal: number;
  counts: Record<VerificationStatus, number>;
  blockingCount: number;
  coveragePercent: number;
} {
  const resolvedExpected =
    typeof expectedTotal === 'number' && expectedTotal > 0
      ? expectedTotal
      : Math.max(1, statuses.length + explicitMissingCount);

  const missingCount = Math.max(
    explicitMissingCount,
    resolvedExpected - statuses.length
  );

  const counts: Record<VerificationStatus, number> = {
    VERIFIED: 0,
    MISMATCH: 0,
    NEEDS_REVIEW: 0,
    MISSING: missingCount,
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
    statuses.length > 0 &&
    statuses.length === resolvedExpected &&
    counts.VERIFIED === resolvedExpected &&
    blockingCount === 0;

  return {
    publishStatus: isReady ? 'READY' : 'BLOCKED',
    expectedTotal: resolvedExpected,
    counts,
    blockingCount,
    coveragePercent:
      resolvedExpected > 0
        ? Math.round((statuses.length / resolvedExpected) * 1000) / 10
        : 0,
  };
}

export function validateCbtGovernanceSample(
  sample: {
    questionNumber: number;
    originalQuestionNumber?: number;
    sectionId: string;
    languageMode?: 'BILINGUAL_EN_HI' | 'ENGLISH_ONLY';
    textEn: string;
    textHi: string | null;
    options: Array<{
      id: string;
      textEn: string;
      textHi: string | null;
      isCorrect: boolean;
    }>;
  },
  policy: {
    minOptions?: number;
    maxOptions?: number;
    allowMultipleCorrect?: boolean;
  } = {}
): { valid: boolean; violations: string[] } {
  const violations: string[] = [];
  const minOptions = policy.minOptions ?? 2;
  const maxOptions = policy.maxOptions ?? 6;
  const allowMultipleCorrect = policy.allowMultipleCorrect ?? false;

  const latexRegex =
    /\\(?:frac|sqrt|times|div|alpha|beta|theta|pi|angle|triangle|cong|leq|geq|neq|pm)\b|\$/;
  const htmlTagRegex = /<\/?(?:u|b|i|s|strike|ins|del)\b[^>]*>/i;

  if (!sample.textEn.trim()) {
    violations.push('Question English text cannot be empty.');
  }
  if (sample.textEn.length > 20000) {
    violations.push('Question text exceeds 20,000 character limit.');
  }
  if (
    latexRegex.test(sample.textEn) ||
    (sample.textHi && latexRegex.test(sample.textHi))
  ) {
    violations.push('Zero-LaTeX violation: LaTeX mathematical markup detected.');
  }
  if (
    htmlTagRegex.test(sample.textEn) ||
    (sample.textHi && htmlTagRegex.test(sample.textHi))
  ) {
    violations.push('Flutter formatting violation: HTML tag (e.g. <u>) detected.');
  }

  // English section rule depends strictly on sectionId or languageMode, never hardcoded Q76-Q100
  const isEnglishSection =
    sample.languageMode === 'ENGLISH_ONLY' ||
    sample.sectionId === 'SEC_4_ENGLISH' ||
    sample.sectionId.toUpperCase().includes('ENGLISH');

  if (isEnglishSection) {
    if (sample.textHi !== null) {
      violations.push(
        'English Comprehension governance violation: textHi must be strictly null.'
      );
    }
    for (const opt of sample.options) {
      if (opt.textHi !== null) {
        violations.push(
          `Option ${opt.id} governance violation: textHi must be strictly null in English Comprehension.`
        );
      }
    }
  } else if (sample.textHi && sample.textHi.trim() === sample.textEn.trim()) {
    violations.push(
      'Bilingual violation: English text was silently copied into textHi.'
    );
  }

  if (
    sample.options.length < minOptions ||
    sample.options.length > maxOptions
  ) {
    violations.push(
      `Expected between ${minOptions} and ${maxOptions} options, found ${sample.options.length}.`
    );
  } else {
    const expectedIds = VALID_OPTION_ID_SEQ.slice(0, sample.options.length);
    const actualIds = sample.options.map((o) => o.id.trim().toUpperCase());
    if (actualIds.join(',') !== expectedIds.join(',')) {
      violations.push(
        `Option IDs must be sequential [${expectedIds.join(', ')}], found [${actualIds.join(', ')}].`
      );
    }
  }

  const correctCount = sample.options.filter((o) => o.isCorrect).length;
  if (allowMultipleCorrect) {
    if (correctCount < 1) {
      violations.push(
        `Expected at least 1 correct option, found ${correctCount}.`
      );
    }
  } else if (correctCount !== 1) {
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
