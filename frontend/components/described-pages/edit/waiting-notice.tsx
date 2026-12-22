'use client'

/**
 * PRD-288 Wave 3 (§11.6, D42) — a saved version that waits for approval: whose approval, the note
 * when there is one, and for the manager who may decide: Compare, Approve and Refuse.
 */
import { Button } from '@/components/ui/button'
import { useDecideModulePageVersion } from '@/hooks/use-module-page-edit'
import {
  APPROVE,
  COMPARE,
  NOTE_PREFIX,
  REFUSE,
  WAITING_BY_YOU,
  WAITING_FOR_YOU,
} from '@/lib/described-pages/edit/labels'
import type { WaitingVersion } from '@/lib/described-pages/types'

interface WaitingNoticeProps {
  readonly moduleId: string
  readonly pageId: string
  readonly waiting: WaitingVersion
  readonly onCompare: () => void
}

export function WaitingNotice({ moduleId, pageId, waiting, onCompare }: WaitingNoticeProps) {
  const decide = useDecideModulePageVersion(moduleId, pageId)
  const choose = (decision: 'approve' | 'refuse') => decide.mutate({ versionId: waiting.version, decision })
  return (
    <div className="space-y-1" data-testid="page-waiting">
      <p className="text-sm text-foreground">{waiting.by_you ? WAITING_BY_YOU : WAITING_FOR_YOU}</p>
      {waiting.note && <p className="text-xs text-muted-foreground">{NOTE_PREFIX}{waiting.note}</p>}
      {!waiting.by_you && (
        <div className="flex flex-wrap gap-2">
          <Button size="sm" variant="outline" onClick={onCompare}>{COMPARE}</Button>
          <Button size="sm" disabled={decide.isLoading} onClick={() => choose('approve')}>{APPROVE}</Button>
          <Button size="sm" variant="outline" disabled={decide.isLoading} onClick={() => choose('refuse')}>{REFUSE}</Button>
        </div>
      )}
    </div>
  )
}
