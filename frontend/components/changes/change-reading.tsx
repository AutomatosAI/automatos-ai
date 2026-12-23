'use client'

/**
 * PRD-316 §4.3 — the exact change, read and hashed on this page, and under it the way to sign it. A document that
 * does not match what the server named shows why, and no button.
 */
import { Button } from '@/components/ui/button'
import { useChange } from '@/hooks/use-changes'
import type { ChangeDetail } from '@/lib/api/changes'

import { ChangeFacts } from './change-facts'
import { SignBar } from './sign-bar'
import { useReadChange } from './use-read-change'
import { LOAD_FAILED, ONLY_DECIDERS, TRY_AGAIN } from './words'

function Loaded({ change, readAt }: { readonly change: ChangeDetail; readonly readAt: number }) {
  const { read, problem } = useReadChange(change)
  if (problem !== null) return <p role="alert" className="m-0 text-sm text-destructive">{problem}</p>
  if (read === null) return <p className="m-0 text-sm text-muted-foreground">Checking the change…</p>
  return (
    <>
      <ChangeFacts read={read} />
      {change.signing !== null && <SignBar change={change} signing={change.signing} read={read} readAt={readAt} />}
      {change.signing === null && change.state === 'drafted' && <p className="m-0 text-xs text-muted-foreground">{ONLY_DECIDERS}</p>}
    </>
  )
}

export function ChangeReading({ changeId }: { readonly changeId: string }) {
  const { data, isError, refetch, dataUpdatedAt } = useChange(changeId)
  if (data) return <Loaded change={data} readAt={dataUpdatedAt} />
  if (!isError) return <p className="m-0 text-sm text-muted-foreground">Loading the change…</p>
  return (
    <div role="alert" className="flex items-center gap-2 text-sm">
      {LOAD_FAILED} <Button size="sm" variant="outline" onClick={() => void refetch()}>{TRY_AGAIN}</Button>
    </div>
  )
}
