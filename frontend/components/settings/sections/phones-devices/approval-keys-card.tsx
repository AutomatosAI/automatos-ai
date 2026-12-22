'use client'

/**
 * PRD-316 §4.2 — a person's own approval keys, in Settings → Phones & devices. The card is drawn only where an
 * Executor is connected or the person already has a key, so an install that does not use signed approvals never
 * sees it. A sign-in with no person behind it (403) has no keys, and gets no card either.
 */
import { useState } from 'react'
import { KeyRound } from 'lucide-react'

import { APPROVAL_KEYS_ANCHOR } from '@/components/changes/words'
import { DESTRUCTIVE_OUTLINE_BUTTON, OUTLINE_BUTTON } from '@/components/settings/parts/chips'
import { SettingsCard } from '@/components/settings/parts/settings-card'
import { CopyLine } from '@/components/settings/sections/session-mode/copy-line'
import { Button } from '@/components/ui/button'
import { useApproverKeys } from '@/hooks/use-changes'
import type { ApiHttpError } from '@/lib/api-client'
import type { ApproverKey, ApproverKeys } from '@/lib/api/changes'
import { whyNoPasskeys } from '@/lib/changes/passkeys'

import { AddApprovalKeyDialog } from './add-approval-key-dialog'
import {
  ADD_KEY, KEYS_FAILED, KEYS_LINE, KEYS_RETRY, KEYS_TITLE, LINES_LABEL, NO_KEYS, REMOVE_KEY, SHOW_LINES, configLines, keyFacts,
  knownWords, removeLabel,
} from './approval-keys-copy'
import { RemoveApprovalKeyDialog } from './remove-approval-key-dialog'

const FORBIDDEN = 403
const LINE = 'm-0 text-[12.5px] leading-normal text-muted-foreground'

interface KeyItemProps {
  readonly of: ApproverKey
  readonly mine: ApproverKeys
  readonly readOnly: boolean
  readonly onRemove: (key: ApproverKey) => void
}

function KeyItem({ of: key, mine, readOnly, onRemove }: KeyItemProps) {
  return (
    <li className="flex flex-wrap items-center gap-x-3.5 gap-y-2 py-4" data-testid={`approval-key-${key.keyid}`}>
      <span aria-hidden="true" className="grid h-9 w-9 shrink-0 place-items-center rounded-lg bg-muted/60 text-foreground"><KeyRound className="h-4 w-4" /></span>
      <div className="flex min-w-[12rem] flex-1 flex-col gap-0.5">
        <p className="m-0 truncate text-sm font-medium text-foreground">{key.name}</p>
        <p className={LINE}>{keyFacts(key)}</p>
        <p className={LINE}>{knownWords(key, mine.executors)}</p>
      </div>
      {!readOnly && (
        <Button type="button" variant="outline" className={DESTRUCTIVE_OUTLINE_BUTTON} aria-label={removeLabel(key.name)} onClick={() => onRemove(key)}>
          {REMOVE_KEY}
        </Button>
      )}
      <details className="w-full text-[12.5px]">
        <summary className="cursor-pointer text-muted-foreground">{SHOW_LINES}</summary>
        <div className="mt-2"><CopyLine value={configLines(key, mine.site)} label={LINES_LABEL} /></div>
      </details>
    </li>
  )
}

function Keys({ mine, readAt, readOnly }: { readonly mine: ApproverKeys; readonly readAt: number; readonly readOnly: boolean }) {
  const [adding, setAdding] = useState(false)
  const [removing, setRemoving] = useState<ApproverKey | null>(null)
  const problem = whyNoPasskeys(mine.site)
  return (
    <>
      {mine.keys.length === 0 ? <p className="m-0 py-4 text-sm text-muted-foreground">{NO_KEYS}</p> : (
        <ul className="m-0 flex list-none flex-col divide-y divide-border/60 p-0">
          {mine.keys.map((key) => <KeyItem key={key.id} of={key} mine={mine} readOnly={readOnly} onRemove={setRemoving} />)}
        </ul>
      )}
      {!readOnly && (
        <div className="py-4">
          {problem ? <p className={LINE}>{problem}</p> : (
            <Button type="button" variant="outline" className={OUTLINE_BUTTON} onClick={() => setAdding(true)}>{ADD_KEY}</Button>
          )}
        </div>
      )}
      {adding && <AddApprovalKeyDialog mine={mine} readAt={readAt} onClose={() => setAdding(false)} />}
      {removing && <RemoveApprovalKeyDialog target={removing} onClose={() => setRemoving(null)} />}
    </>
  )
}

function KeysFailed({ onRetry }: { readonly onRetry: () => void }) {
  return (
    <div role="alert" className="flex items-center gap-3 py-4 text-sm">
      {KEYS_FAILED} <Button type="button" variant="outline" className={OUTLINE_BUTTON} onClick={onRetry}>{KEYS_RETRY}</Button>
    </div>
  )
}

export function ApprovalKeysCard({ readOnly }: { readonly readOnly: boolean }) {
  const { data, error, refetch, dataUpdatedAt } = useApproverKeys()
  const used = data !== undefined && (data.keys.length > 0 || data.executors.length > 0)
  const failed = data === undefined && error !== null && (error as ApiHttpError).status !== FORBIDDEN
  if (!used && !failed) return null
  return (
    <div id={APPROVAL_KEYS_ANCHOR}>
      <SettingsCard alwaysOpen title={KEYS_TITLE} description={KEYS_LINE} testId="approval-keys">
        {data ? <Keys mine={data} readAt={dataUpdatedAt} readOnly={readOnly} /> : <KeysFailed onRetry={() => void refetch()} />}
      </SettingsCard>
    </div>
  )
}
