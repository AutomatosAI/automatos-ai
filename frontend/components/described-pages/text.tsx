/**
 * PRD-288 §11.4 — `Text`: a paragraph of plain text. The string is a text node and never markup: a page
 * has no HTML (§11.4), so `<b>x</b>` shows those characters.
 */
export function Text({ text }: { text: string }) {
  return <p className="whitespace-pre-line text-sm text-muted-foreground">{text}</p>
}
