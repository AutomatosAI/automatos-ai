/** What someone who isn't an engineer reads on a page: everything but the parts titled "Details for engineers". */
export function plainText(root: HTMLElement = document.body): string {
  const copy = root.cloneNode(true) as HTMLElement
  copy.querySelectorAll('details').forEach((part) => {
    if (part.querySelector('summary')?.textContent === 'Details for engineers') part.remove()
  })
  return copy.textContent ?? ''
}

/** Words that belong among the details, and the pages' old names. */
export const ENGINEERS_WORDS = /\b(baselines?|scorecards?|provenance|digest|attestations?|sandbox(es)?|blueprints?|PRs?|SHA|commits?|branch(es)?|repositor(y|ies)|pull requests?|module|Apps & Change Proofs|Deploy Targets?|PR Review Bot|Compound Learnings?)\b/i

/** The levels of the page's headings, in order: the first is 1 and none skips a level on the way down. */
export function headingsInOrder(root: HTMLElement = document.body): boolean {
  const levels = Array.from(root.querySelectorAll('h1,h2,h3,h4,h5,h6')).map((one) => Number(one.tagName[1]))
  return levels[0] === 1 && levels.filter((level) => level === 1).length === 1 && levels.every((level, i) => i === 0 || level <= levels[i - 1] + 1)
}
