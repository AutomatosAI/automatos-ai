'use client'

/**
 * PRD-288 §11.4 and §11.7 — what every component of a described page needs besides its own properties:
 * the module's id and row, the page's id, its records answer (null when it could not be read), its pages by id, the
 * record the address names, and the document's components by id. Given once by the page
 * (./described-page.tsx); each component reads it with `useDescribedPage`.
 */
import { createContext, useContext, type ReactNode } from 'react'

import { CANNOT_READ_TYPE, UNREADABLE_RECORDS, unknownTypeSentence } from '@/lib/described-pages/labels'
import type { PageComponent, RecordTypeView, RecordsAnswer } from '@/lib/described-pages/types'
import { typeOf } from '@/lib/described-pages/values'
import type { ModulePartPage, ModuleRow } from '@/lib/modules/types'

export interface DescribedPageScope {
  readonly moduleId: string
  /** The page's id: a room or ticket button asks the server what it opens on this page (PRD-290 §5.6). */
  readonly pageId: string
  readonly row: ModuleRow
  readonly records: RecordsAnswer | null
  readonly pages: ReadonlyMap<string, ModulePartPage>
  readonly recordId: string | null
  readonly components: ReadonlyMap<string, PageComponent>
}

const DescribedPageContext = createContext<DescribedPageScope | null>(null)

export function DescribedPageProvider({ scope, children }: { scope: DescribedPageScope; children: ReactNode }) {
  return <DescribedPageContext.Provider value={scope}>{children}</DescribedPageContext.Provider>
}

/** The page's scope; a component drawn outside a described page is a programming error. */
export function useDescribedPage(): DescribedPageScope {
  const scope = useContext(DescribedPageContext)
  if (scope === null) throw new Error('A described page component was drawn outside a described page.')
  return scope
}

/** A type this part may use, or the sentence that says why it cannot. */
export type TypeGate = { readonly type: RecordTypeView; readonly records: RecordsAnswer } | { readonly note: string }

/** The type a component names, when the module has it (and, with `toRead`, the caller may read it). */
export function gateType(records: RecordsAnswer | null, name: string, toRead: boolean): TypeGate {
  if (records === null) return { note: UNREADABLE_RECORDS }
  const type = typeOf(records, name)
  if (type === undefined) return { note: unknownTypeSentence(name) }
  if (toRead && !type.can_read) return { note: CANNOT_READ_TYPE }
  return { type, records }
}

/** One plain sentence in a part's place. */
export function PartNote({ children }: { children: ReactNode }) {
  return <p className="text-sm text-muted-foreground">{children}</p>
}
