/**
 * PRD-288 §11.4 — `Columns`: two or three children side by side, one under another on a narrow screen.
 */
import type { ReactNode } from 'react'

const WIDE_COLUMNS: Readonly<Record<number, string>> = {
  2: 'md:grid-cols-2',
  3: 'md:grid-cols-3',
}

export function Columns({ count, children }: { count: number; children: ReactNode }) {
  return <div className={`grid grid-cols-1 gap-6 ${WIDE_COLUMNS[count] ?? ''}`}>{children}</div>
}
