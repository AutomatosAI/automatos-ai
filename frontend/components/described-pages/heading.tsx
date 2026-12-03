/**
 * PRD-288 §11.4 — `Heading`: a heading, its text drawn as plain text.
 */
export function Heading({ text }: { text: string }) {
  return <h2 className="text-lg font-semibold text-foreground">{text}</h2>
}
