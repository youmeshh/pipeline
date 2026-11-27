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

test('evaluateShiftPublishGate reaches READY only when 100% of questions are VERIFIED', () => {
  const statuses: VerificationStatus[] = Array(100).fill('VERIFIED');
  const result = evaluateShiftPublishGate(100, statuses);
  assert.equal(result.publishStatus, 'READY');
  assert.equal(result.blockingCount, 0);
});

test('validateCbtGovernanceSample rejects LaTeX markup, HTML underline tags, and non-null Hindi in Section 4', () => {
  const badSample = {
    questionNumber: 82,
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
