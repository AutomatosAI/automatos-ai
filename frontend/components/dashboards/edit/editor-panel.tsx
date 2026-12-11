'use client'

/**
 * PRD-300 §5.13 (US-215) — the editor, beside the dashboard (a sheet from the bottom on a narrow screen, as the panel
 * for one tile is), so the page shows each change as it is made: "Change this dashboard", the line that nothing is
 * saved until this version is saved, the sentence of an edit that was refused, the list, "Add to this dashboard" and
 * Cancel. The version is saved from the band above the changed dashboard (Save this version, with its note).
 */
import type { ReactNode } from 'react'

import { Button } from '@/components/ui/button'
import { Sheet, SheetContent, SheetDescription, SheetTitle } from '@/components/ui/sheet'
import { useIsTabletOrBelow } from '@/hooks/use-mobile'
import { CANCEL, EDITOR_HINT, EDITOR_TITLE } from '@/lib/dashboards/labels'

import { BAR_BUTTON } from '../open/bar-button'

export interface EditorPanelProps {
  readonly refused: string | null
  readonly onCancel: () => void
  /** The list and "Add to this dashboard". */
  readonly children: ReactNode
}

function Body({ refused, onCancel, children }: EditorPanelProps) {
  return (
    <>
      {refused !== null && (
        <p role="alert" className="rounded-lg border border-border bg-card px-3 py-2 text-[13px] text-foreground" data-testid="editor-refused">
          {refused}
        </p>
      )}
      {children}
      <div className="flex justify-end gap-2">
        <Button type="button" size="sm" variant="outline" className={BAR_BUTTON} onClick={onCancel}>
          {CANCEL}
        </Button>
      </div>
    </>
  )
}

export function EditorPanel(props: EditorPanelProps) {
  const narrow = useIsTabletOrBelow()
  if (narrow) {
    return (
      <Sheet open onOpenChange={(open) => (open ? undefined : props.onCancel())}>
        <SheetContent side="bottom" className="flex max-h-[85vh] flex-col gap-3.5 overflow-y-auto" aria-label={EDITOR_TITLE}>
          <SheetTitle className="font-serif text-[21px] font-medium">{EDITOR_TITLE}</SheetTitle>
          <SheetDescription className="text-[13px]">{EDITOR_HINT}</SheetDescription>
          <Body {...props} />
        </SheetContent>
      </Sheet>
    )
  }
  return (
    <aside aria-label={EDITOR_TITLE} className="flex w-[440px] flex-none flex-col gap-3.5 self-start rounded-xl border border-border bg-popover p-5" data-testid="dashboard-editor">
      <h2 className="font-serif text-[21px] font-medium">{EDITOR_TITLE}</h2>
      <p className="text-[13px] text-muted-foreground">{EDITOR_HINT}</p>
      <Body {...props} />
    </aside>
  )
}
