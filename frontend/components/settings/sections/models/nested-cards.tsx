/**
 * PRD-315 1.2, D1 — cards inside a card's body (Add a provider, the install's group). A card's body indents its rows
 * under the title; on a phone these cards take that indent back, so a key box inside two cards still fits the width.
 */
import type { ReactNode } from 'react'

export function NestedCards({ children }: { readonly children: ReactNode }) {
  return <div className="-ml-10 -mr-3 flex flex-col gap-3 py-2 sm:mx-0">{children}</div>
}
