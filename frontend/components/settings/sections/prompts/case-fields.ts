/**
 * PRD-294 §4.5 — a test case as its form holds it, and back. The input's names are the ones the case already has;
 * a new case takes the names of the prompt's other cases (every prompt ships with starter cases), else the names
 * the code fills in. Checks are written one per line.
 */
import type { PromptTestCase, PromptTestCaseInput } from '@/lib/api/system-prompts'

import { linesOf } from './prompt-model'

export interface CaseFields {
  readonly name: string
  readonly input: Readonly<Record<string, string>>
  readonly mustContain: string
  readonly mustNotContain: string
  readonly expectation: string
}

/** The input names a new case of this prompt takes. */
export function inputNamesFor(cases: readonly PromptTestCase[], placeholders: readonly string[]): string[] {
  const first = cases[0]
  return first ? Object.keys(first.input) : [...placeholders]
}

export function fieldsOf(testCase: PromptTestCase | null, names: readonly string[]): CaseFields {
  if (testCase) {
    return {
      name: testCase.name,
      input: { ...testCase.input },
      mustContain: testCase.must_contain.join('\n'),
      mustNotContain: testCase.must_not_contain.join('\n'),
      expectation: testCase.expectation ?? '',
    }
  }
  return { name: '', input: Object.fromEntries(names.map((name) => [name, ''])), mustContain: '', mustNotContain: '', expectation: '' }
}

/**
 * The fields with exactly these input names: one the case has keeps its value, a new one is empty, any other goes.
 * A workspace's own prompt refuses a case that names more or fewer (PRD-307).
 */
export function withNames(fields: CaseFields, names: readonly string[]): CaseFields {
  return { ...fields, input: Object.fromEntries(names.map((name) => [name, fields.input[name] ?? ''])) }
}

export function bodyOf(fields: CaseFields): PromptTestCaseInput {
  return {
    name: fields.name.trim(),
    input: { ...fields.input },
    must_contain: linesOf(fields.mustContain),
    must_not_contain: linesOf(fields.mustNotContain),
    expectation: fields.expectation.trim() || null,
  }
}

/** A case needs a name and at least one check before it can be saved. */
export function isComplete(fields: CaseFields): boolean {
  const body = bodyOf(fields)
  const checks = body.must_contain.length + body.must_not_contain.length + (body.expectation ? 1 : 0)
  return body.name !== '' && checks > 0
}

/** Whether two forms hold the same case, field by field. */
export function sameFields(a: CaseFields, b: CaseFields): boolean {
  const names = new Set([...Object.keys(a.input), ...Object.keys(b.input)])
  return a.name === b.name && a.mustContain === b.mustContain && a.mustNotContain === b.mustNotContain
    && a.expectation === b.expectation && [...names].every((name) => (a.input[name] ?? '') === (b.input[name] ?? ''))
}
