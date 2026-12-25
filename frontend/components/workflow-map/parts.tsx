import type { Part } from '@/types/workflows'

/** A sentence of a card, with each fact it uses as a chip. */
export function Parts({ parts }: { parts: Part[] }) {
  return (
    <>
      {parts.map((part, at) =>
        part.fact ? (
          <span key={at} className="rounded bg-primary/10 px-1 py-px font-medium text-foreground ring-1 ring-inset ring-primary/20">
            {part.fact}
          </span>
        ) : (
          <span key={at}>{part.text}</span>
        ),
      )}
    </>
  )
}
