/**
 * PRD-288 §11.4 — `Stack`: its children, top to bottom. The page draws each child (./component-view.tsx).
 */
import type { ReactNode } from 'react'

export function Stack({ children }: { children: ReactNode }) {
  return <div className="space-y-6">{children}</div>
}
