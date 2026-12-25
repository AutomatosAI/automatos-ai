import { sayTime } from './say'
import type { Value } from '@/types/workflows'

const A_TIME = /^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}/

/** A value as a person reads it. */
export function sayValue(value: unknown): string {
  if (value === null || value === undefined || value === '') return 'nothing'
  if (typeof value === 'boolean') return value ? 'yes' : 'no'
  if (typeof value === 'string') return A_TIME.test(value) ? sayTime(value) : value
  if (Array.isArray(value)) return value.length ? value.map(sayValue).join(', ') : 'none'
  if (typeof value === 'object') return Object.entries(value).map(([name, one]) => `${name}: ${sayValue(one)}`).join(', ')
  return String(value)
}

/** From here a value scrolls in its own box, so a person without a mouse has to be able to reach it. */
const LONG = 400

function Shown({ label, value }: Value) {
  const said = sayValue(value)
  const scrolls = said.length > LONG || said.split('\n').length > 12
  return (
    <dd
      {...(scrolls && { tabIndex: 0, role: 'region', 'aria-label': label })}
      className="max-h-60 min-w-0 overflow-y-auto whitespace-pre-wrap break-words text-foreground focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
    >
      {said}
    </dd>
  )
}

/** Names and their values. A long text keeps its lines, and scrolls when it is very long. */
export function Values({ values, className }: { values: Value[]; className?: string }) {
  if (values.length === 0) return null
  return (
    <dl className={className}>
      {values.map(({ label, value }, at) => (
        <div key={at} className="flex flex-wrap gap-x-1.5">
          <dt className="shrink-0 text-muted-foreground">{label}:</dt>
          <Shown label={label} value={value} />
        </div>
      ))}
    </dl>
  )
}
