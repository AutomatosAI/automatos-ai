'use client'

/**
 * PRD-300 §5.13 (US-215) — leaving a dashboard while it is changed by hand asks first: Save, Discard or Stay, the
 * question every page with unsaved changes asks (PRD-291's shared leave guard: an in-app link such as another
 * dashboard in the side menu, Back and Forward, and closing the tab). Only a change made by hand counts: a change Auto
 * drafted is held in Data's store and waits on the dashboard however the person moves.
 *
 * Save saves the change as a version made from the version the editor started from (`baseVersion`), as the band's
 * Save does; someone saving since refuses it with the server's sentence, and the change stays. Discard drops it.
 */
import type { ReactNode } from 'react'

import { DraftProvider, useDraftPart } from '@/components/shared/page/draft/draft-registry'
import { LeaveGuard } from '@/components/shared/page/draft/leave-guard'
import { useSaveDashboardVersion } from '@/hooks/use-dashboard-edit'
import type { PageMessage } from '@/lib/dashboards/types'

import { versionSentence } from '../draft/outcomes'

const PART_ID = 'dashboard'
const AREAS = [{ id: PART_ID, label: PART_ID }] as const

/** A dashboard is one page on its own path: any other path leaves it. */
function samePath(fromPath: string, toPath: string): boolean {
  return fromPath === toPath
}

export interface EditorLeaveGuardProps {
  readonly dashboardId: string
  /** The dashboard's title, named in the question. */
  readonly title: string
  /** Something was changed by hand and not saved. */
  readonly dirty: boolean
  /** The document as changed. */
  readonly document: PageMessage
  /** The shown version the change was made from. */
  readonly baseVersion: string | null
  readonly onSaved: (sentence: string) => void
  readonly onDiscard: () => void
  readonly children: ReactNode
}

/** The change made by hand as the page's one unsaved part. */
function EditorPart({ dashboardId, title, dirty, document, baseVersion, onSaved, onDiscard }: Omit<EditorLeaveGuardProps, 'children'>) {
  const save = useSaveDashboardVersion(dashboardId)
  useDraftPart({
    id: PART_ID,
    area: PART_ID,
    label: title,
    dirty,
    save: async () => {
      const change = await save.mutateAsync({ document, baseVersion })
      onSaved(versionSentence(change))
    },
    discard: onDiscard,
  })
  return null
}

export function EditorLeaveGuard({ children, ...part }: EditorLeaveGuardProps) {
  return (
    <DraftProvider areas={AREAS}>
      <LeaveGuard name={part.title} samePage={samePath}>
        <EditorPart {...part} />
        {children}
      </LeaveGuard>
    </DraftProvider>
  )
}
