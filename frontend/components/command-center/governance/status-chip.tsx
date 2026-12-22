/** The decision so far, as a small outlined word at the corner of an approval's card. */
import type { ReactNode } from 'react'

const REFUSED = 'hsl(0 62% 38%)'
const STATUS_TONES: Readonly<Record<string, string>> = Object.freeze({
  granted: 'hsl(82 30% 33%)',
  denied: REFUSED,
  expired: REFUSED,
  revoked: 'hsl(38 78% 27%)',
})
const WAITING_TONE = 'hsl(213 51% 45%)'

/** `status` is the store's value, which picks the colour; the word is the caller's. */
export function StatusChip({ status, children }: { readonly status: string; readonly children: ReactNode }) {
  const tone = STATUS_TONES[status] ?? WAITING_TONE
  return (
    <span
      className="shrink-0 rounded px-1.5 py-0.5 text-[10px] font-medium uppercase tracking-wide"
      style={{ color: tone, border: `1px solid ${tone}` }}
    >
      {children}
    </span>
  )
}
