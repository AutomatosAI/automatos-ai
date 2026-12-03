import type { PageDocument } from '@/lib/described-pages/types'

/** Changes the editor's copy of the document: the edit gets the current copy and returns a new one. */
export type ApplyEdit = (edit: (doc: PageDocument) => PageDocument) => void
