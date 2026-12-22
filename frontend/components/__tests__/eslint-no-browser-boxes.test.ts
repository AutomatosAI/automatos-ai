import { describe, it, expect } from 'vitest'
import { readFileSync } from 'fs'
import path from 'path'
// @ts-expect-error eslint ships no bundled types and @types/eslint is not a dependency
import { Linter } from 'eslint'

type LintMessage = { ruleId: string | null }

// PRD-315 8.5: no page asks or reports with the browser's own box. A delete asks through
// components/shared/delete-confirmation.tsx; a failure is a toast or a line in the page. The rule in the
// real .eslintrc.json is run here against fixtures; scripts/check-changed-lines-eslint.js enforces it on
// the lines a change touches.

const eslintrc = JSON.parse(readFileSync(path.resolve(__dirname, '..', '..', '.eslintrc.json'), 'utf8'))
const linter = new Linter()
const options = {
  parserOptions: { ecmaVersion: 2021, sourceType: 'module' },
  env: { browser: true, es2021: true },
  rules: { 'no-alert': eslintrc.rules['no-alert'] },
}

const flagged = (code: string): boolean =>
  (linter.verify(code, options) as LintMessage[]).some((message) => message.ruleId === 'no-alert')

describe('no browser alert, confirm or prompt box', () => {
  it.each([
    "if (confirm('Delete it?')) remove()",
    "if (window.confirm('Delete it?')) remove()",
    "alert('It failed')",
    "window.alert('It failed')",
    "const reason = window.prompt('Why?')",
  ])('refuses %s', (code) => {
    expect(flagged(code)).toBe(true)
  })

  it.each([
    "const confirm = () => remove(); confirm()",
    "function Dialog({ confirm }) { return confirm() }",
    "reset.confirm()",
    "toast.error('It failed')",
  ])('allows %s', (code) => {
    expect(flagged(code)).toBe(false)
  })
})
