import type { Edited } from '@/lib/dashboards/edit'
import type { PageMessage } from '@/lib/dashboards/types'

/**
 * Changes the editor's copy of the page's message: the edit gets the current copy and answers the next one, or the
 * same one and the sentence that says why it stays (PRD-300 US-221).
 */
export type ApplyEdit = (edit: (message: PageMessage) => Edited) => void
