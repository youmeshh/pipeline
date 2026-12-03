import test from 'node:test';
import assert from 'node:assert/strict';
import {
  evaluateShiftPublishGate,
  validateCbtGovernanceSample,
  filterModulesByQuery,
  type VerificationStatus,
  type PipelineModuleDescriptor,
} from './pipelineRules';

test('evaluateShiftPublishGate blocks shift when any question is MISMATCH or NEEDS_REVIEW (01 Oct 2026 Pilot 76/15/9)', () => {
  const statuses: VerificationStatus[] = [
    ...Array(76).fill('VERIFIED'),
    ...Array(15).fill('MISMATCH'),
    ...Array(9).fill('NEEDS_REVIEW'),
  ];
  const result = evaluateShiftPublishGate(100, statuses);
  assert.equal(result.publishStatus, 'BLOCKED');
  assert.equal(result.counts.VERIFIED, 76);
  assert.equal(result.counts.MISMATCH, 15);
  assert.equal(result.counts.NEEDS_REVIEW, 9);
  assert.equal(result.blockingCount, 24);
  assert.equal(result.coveragePercent, 100);
});

test('evaluateShiftPublishGate supports dynamic non-100 question shifts (e.g. 25Q section or inferred count)', () => {
  const statuses25: VerificationStatus[] = Array(25).fill('VERIFIED');
  const result25 = evaluateShiftPublishGate(null, statuses25);
  assert.equal(result25.publishStatus, 'READY');
  assert.equal(result25.expectedTotal, 25);
  assert.equal(result25.blockingCount, 0);

  // If 1 question is missing from a 25-question sequence, shift is BLOCKED
  const resultMissing = evaluateShiftPublishGate(null, statuses25.slice(0, 24), 1);
  assert.equal(resultMissing.publishStatus, 'BLOCKED');
  assert.equal(resultMissing.expectedTotal, 25);
  assert.equal(resultMissing.counts.MISSING, 1);
});

test('validateCbtGovernanceSample rejects LaTeX markup, HTML underline tags, and non-null Hindi in English Comprehension regardless of question number', () => {
  const badSample = {
    questionNumber: 12, // Not in 76..100, proving no hardcoded Q76-Q100 assumption
    originalQuestionNumber: 2112,
    sectionId: 'SEC_4_ENGLISH',
    textEn: 'Select synonym of <u>RESILIENT</u> with $\\frac{1}{2}$',
    textHi: 'Should be null',
    options: [
      { id: 'A', textEn: 'Strong', textHi: null, isCorrect: true },
      { id: 'B', textEn: 'Weak', textHi: null, isCorrect: false },
      { id: 'C', textEn: 'Fragile', textHi: null, isCorrect: false },
      { id: 'D', textEn: 'Soft', textHi: null, isCorrect: false },
    ],
  };
  const check = validateCbtGovernanceSample(badSample);
  assert.equal(check.valid, false);
  assert.equal(check.violations.length, 3);
});

test('validateCbtGovernanceSample supports 5-option questions (A..E) and configurable multiple correct answers', () => {
  const fiveOptSample = {
    questionNumber: 1,
    originalQuestionNumber: 201,
    sectionId: 'SEC_3_QUANT',
    textEn: 'Which of the following numbers are prime factors of 30?',
    textHi: 'निम्नलिखित में से कौन सी संख्याएँ 30 के अभाज्य गुणनखंड हैं?',
    options: [
      { id: 'A', textEn: '2', textHi: '2', isCorrect: true },
      { id: 'B', textEn: '4', textHi: '4', isCorrect: false },
      { id: 'C', textEn: '5', textHi: '5', isCorrect: true },
      { id: 'D', textEn: '8', textHi: '8', isCorrect: false },
      { id: 'E', textEn: '9', textHi: '9', isCorrect: false },
    ],
  };

  // Blocked when allowMultipleCorrect is false
  const singleCheck = validateCbtGovernanceSample(fiveOptSample, {
    allowMultipleCorrect: false,
  });
  assert.equal(singleCheck.valid, false);

  // Valid when allowMultipleCorrect is true
  const multiCheck = validateCbtGovernanceSample(fiveOptSample, {
    allowMultipleCorrect: true,
  });
  assert.equal(multiCheck.valid, true);
  assert.equal(multiCheck.violations.length, 0);
});

test('filterModulesByQuery filters modules by category and search term accurately', () => {
  const sampleModules: PipelineModuleDescriptor[] = [
    {
      path: 'core/math_extractor.py',
      category: 'core',
      title: 'Math Extractor',
      responsibility: 'Detached KaTeX reconstruction and Unicode normalization',
      keyExports: ['MathExtractor'],
      codePreview: 'class MathExtractor: ...',
    },
    {
      path: 'ai/gemini_adapter.py',
      category: 'ai',
      title: 'Gemini Adapter',
      responsibility: 'Official google-genai SDK adapter',
      keyExports: ['GeminiAdapter'],
      codePreview: 'class GeminiAdapter: ...',
    },
  ];
  assert.equal(filterModulesByQuery(sampleModules, 'core', '').length, 1);
  assert.equal(filterModulesByQuery(sampleModules, 'all', 'katex').length, 1);
  assert.equal(filterModulesByQuery(sampleModules, 'ai', 'katex').length, 0);
});
