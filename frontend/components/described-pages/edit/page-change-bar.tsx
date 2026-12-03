'use client'

/**
 * PRD-288 Wave 3 (§11.6, §11.7) — the bar above a described page: where the page comes from, a
 * newer default, a version that no longer fits, and, for a manager, "Change this page", the
 * comparison and "Back to the default". An ordinary viewer of an ordinary page sees nothing.
 */
import { useState } from 'react'

import { Button } from '@/components/ui/button'
import { useWorkspace } from '@/components/workspace-provider'
import type { CompareAgainst } from '@/hooks/use-module-page-edit'
import {
  CHANGE_THIS_PAGE,
  COMPARE,
  COMPARE_WITH_DEFAULT,
  LOCKED_SENTENCE,
  NEWER_DEFAULT,
  SOURCE_DEFAULT,
  SOURCE_WORKSPACE,
} from '@/lib/described-pages/edit/labels'
import type { ModulePageAnswer, RecordsAnswer } from '@/lib/described-pages/types'

import { BackToDefault } from './back-to-default'
import { PageCompare } from './page-compare'
import { PageEditor } from './page-editor'
import { WaitingNotice } from './waiting-notice'

const MANAGER_ROLES: ReadonlySet<string> = new Set(['owner', 'admin'])

interface PageChangeBarProps {
  readonly moduleId: string
  readonly answer: ModulePageAnswer
  readonly records: RecordsAnswer | undefined
}

function Actions({ answer, moduleId, manager, onEdit, onCompare }: {
  readonly answer: ModulePageAnswer
  readonly moduleId: string
  readonly manager: boolean
  readonly onEdit: () => void
  readonly onCompare: (against: CompareAgainst) => void
}) {
  const changeable = answer.can_change && !answer.locked
  const withdrawable = !!answer.waiting?.by_you
  return (
    <div className="flex flex-wrap gap-2">
      {answer.newer_default && manager && (
        <Button size="sm" variant="outline" onClick={() => onCompare('default')}>{COMPARE}</Button>
      )}
      {changeable && <Button size="sm" onClick={onEdit}>{CHANGE_THIS_PAGE}</Button>}
      {changeable && answer.source === 'workspace' && (
        <Button size="sm" variant="outline" onClick={() => onCompare('default')}>{COMPARE_WITH_DEFAULT}</Button>
      )}
      {((changeable && answer.source === 'workspace') || withdrawable) && (
        <BackToDefault moduleId={moduleId} pageId={answer.page.id} />
      )}
    </div>
  )
}

export function PageChangeBar({ moduleId, answer, records }: PageChangeBarProps) {
  const role = useWorkspace().workspace?.role
  const [editing, setEditing] = useState(false)
  const [comparing, setComparing] = useState<CompareAgainst | null>(null)
  const manager = answer.can_change || (!!role && MANAGER_ROLES.has(role))
  const lockedForManager = answer.locked && !!role && MANAGER_ROLES.has(role)
  const quiet = !answer.can_change && !answer.waiting && !answer.stale && answer.source === 'default' && !lockedForManager
  if (quiet) return null
  return (
    <div className="space-y-2 rounded-xl border border-border bg-card px-4 py-3" data-testid="page-change-bar">
      <p className="text-xs text-muted-foreground">
        <span data-testid="page-source">{answer.source === 'workspace' ? SOURCE_WORKSPACE : SOURCE_DEFAULT}</span>
      </p>
      {answer.stale && <p className="text-sm text-foreground" data-testid="page-stale">{answer.stale}</p>}
      {answer.newer_default && manager && <p className="text-sm text-foreground">{NEWER_DEFAULT}</p>}
      {lockedForManager && <p className="text-sm text-foreground">{LOCKED_SENTENCE}</p>}
      {answer.waiting && (
        <WaitingNotice moduleId={moduleId} pageId={answer.page.id} waiting={answer.waiting} onCompare={() => setComparing('waiting')} />
      )}
      <Actions answer={answer} moduleId={moduleId} manager={manager} onEdit={() => setEditing(true)} onCompare={setComparing} />
      {editing && <PageEditor moduleId={moduleId} answer={answer} records={records} onClose={() => setEditing(false)} />}
      {comparing && <PageCompare moduleId={moduleId} pageId={answer.page.id} against={comparing} onClose={() => setComparing(null)} />}
    </div>
  )
}
