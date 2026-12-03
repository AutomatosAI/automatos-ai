'use client'

/**
 * PRD-290 §4.4, D19 — an agent stored as a session on an install where session mode is off. It shows the
 * session line, says session mode is off here, and offers the one change that works: move the agent to an
 * API model. The button only changes the page's settings form (`runtime: 'api'`); the person then presses
 * Save. No session field is drawn and no session read is made: those routes answer 404 while it is off.
 *
 * When the install could not be asked (`failed`), it says so instead of saying the mode is off.
 * A viewer reads the same lines with no button.
 */
import { Button } from '@/components/ui/button'
import { MOVE_TO_API_HINT, MOVE_TO_API_LABEL, SESSION_MODE_OFF_LINE, SESSION_MODE_UNREAD_LINE } from './model-copy'
import { SessionLine } from './session-shape'

export interface SessionOffNoticeProps {
  readonly canEdit: boolean
  /** The read of session mode failed: nothing was checked. */
  readonly failed: boolean
  readonly onMoveToApi: () => void
}

export function SessionOffNotice({ canEdit, failed, onMoveToApi }: SessionOffNoticeProps) {
  return (
    <section className="space-y-3" data-testid="model-shape-session-off">
      <SessionLine />
      <p className="text-sm text-[hsl(var(--warning))]" data-testid="session-mode-off">
        {failed ? SESSION_MODE_UNREAD_LINE : SESSION_MODE_OFF_LINE}
      </p>
      {canEdit && (
        <div className="space-y-1">
          <Button type="button" variant="outline" size="sm" onClick={onMoveToApi}>
            {MOVE_TO_API_LABEL}
          </Button>
          <p className="text-xs text-muted-foreground">{MOVE_TO_API_HINT}</p>
        </div>
      )}
    </section>
  )
}
