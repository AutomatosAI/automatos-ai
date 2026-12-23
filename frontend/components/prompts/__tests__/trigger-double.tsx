/**
 * PRD-307 §4.3 — "Versions and tests" for the tests of the pages that open it: what the page gave it, as text, and a
 * button that says a version with `WENT_LIVE` went live. Use: vi.mock('@/components/prompts/versions-and-tests', …).
 */
import type { VersionsAndTestsProps } from '../versions-and-tests'

export const WENT_LIVE = 'The words that went live.'

/** What the page gave the button; `undefined` stays out. */
export type Given = Omit<VersionsAndTestsProps, 'onChanged' | 'className'>

export function VersionsAndTests({ onChanged, className: _className, ...given }: VersionsAndTestsProps) {
  return (
    <div data-testid={`versions-${given.target}`}>
      <span data-testid="given">{JSON.stringify(given)}</span>
      <button type="button" onClick={() => onChanged?.(WENT_LIVE)}>went live</button>
    </div>
  )
}

/** The props the page gave the button drawn in `element`. */
export function givenTo(element: HTMLElement): Given {
  return JSON.parse(element.querySelector('[data-testid="given"]')?.textContent ?? '{}') as Given
}
