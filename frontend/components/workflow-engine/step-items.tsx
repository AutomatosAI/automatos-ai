import { STATES } from '@/components/workflow-map/looks'
import type { StepItems } from '@/types/workflows'
import { Values } from './values'

/** How far a step is that is done once for each thing in a list, and what each of them came to. */
export function Items({ items }: { items: StepItems | null }) {
  if (!items) return null
  const { of, done, failed, rows } = items
  return (
    <details open={failed > 0}>
      <summary className="cursor-pointer text-foreground focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring">
        {done} of {of} done{failed > 0 && `, ${failed} failed`}
      </summary>
      <ul tabIndex={0} aria-label="Each of them" className="mt-1 max-h-60 space-y-1 overflow-y-auto focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring">
        {rows.map(({ item, state, why, found }, at) => (
          <li key={at} className="break-words text-muted-foreground">
            <span className="text-foreground">{item}</span>: {STATES[state ?? 'ahead'].says}{why && `. ${why}`}
            <Values values={found} className="pl-3" />
          </li>
        ))}
      </ul>
      {rows.length < of && <p className="text-muted-foreground">And {of - rows.length} more</p>}
    </details>
  )
}
