/** The page as someone reads it before opening "Details for engineers". */
export function textOutsideEngineers(root: HTMLElement = document.body): string {
  const copy = root.cloneNode(true) as HTMLElement
  copy.querySelectorAll('details').forEach((part) => {
    if (part.querySelector(':scope > summary')?.textContent === 'Details for engineers') part.remove()
  })
  return copy.textContent ?? ''
}

export const ENGINEERS_WORDS: readonly RegExp[] = [
  /commit/i, /\bbranch/i, /inline/i, /demoted/i, /resolved/i, /attest/i, /sha256/i, /\bPRD\b/, /\bB[12]\b/,
  /supersede/i, /yaml/i, /\bPR\b/, /pull request/i, /repositor/i, /webhook/i, /\blens/i, /\bglob/i, /\bNLI\b/,
  /ACCEPT|HOLD_FOR_HUMAN|REJECT/, /artifact/i, /\bdiff\b/i, /—/,
]
