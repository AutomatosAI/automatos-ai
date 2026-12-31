'use client'

import { useState } from 'react'
import Link from 'next/link'
import { AlertTriangle, FileEdit } from 'lucide-react'

import { useCanAct } from '@/components/command-center/use-can-act'
import { Button } from '@/components/ui/button'
import { CHANGES } from '@/components/workflow-map/looks'
import { Parts } from '@/components/workflow-map/parts'
import { useSaveDraft, useThrowDraftAway } from '@/hooks/use-workflows-api'
import { formatRelative } from '@/lib/format-relative'
import { cn } from '@/lib/utils'
import { workflowDraftHref, workflowHref } from '@/lib/workflow-links'
import type { Change, Draft, DraftRow, Picture } from '@/types/workflows'
import { ErrorNote } from '@/components/shared'
import { failureOf } from './say'

/** What it fills in when no person starts it. */
export function FilledIn({ given }: { given: Picture['head']['given'] }) {
  return given.length === 0 ? null : (
    <p className="text-sm text-muted-foreground">
      Started by itself, it fills in {given.map(({ label, parts }, at) => <span key={label}>{at > 0 && ', '}{label}: <Parts parts={parts} /></span>)}.
    </p>
  )
}

/** The steps do not say when a run begins, so this does. */
export function HowItStarts({ picture: { head } }: { picture: Picture }) {
  return <div className="space-y-1"><p className="text-sm text-foreground"><span className="font-medium">How it starts: </span>{head.starts}</p><FilledIn given={head.given} /></div>
}

/** Each way in which a change asks for less than before, or what a new workflow does with nobody's yes. */
export function Warnings({ draft: { warnings, definition_id } }: { draft: Pick<Draft, 'warnings' | 'definition_id'> }) {
  if (warnings.length === 0) return null
  return (
    <section aria-label="Look at this first" className="space-y-1 rounded-lg border border-warning bg-warning/10 p-3 text-sm text-foreground">
      <p className="flex items-center gap-1.5 font-medium"><AlertTriangle className="h-4 w-4 text-warning" aria-hidden="true" />{definition_id ? 'This asks for less than before' : 'Look at this first'}</p>
      <ul className="list-disc space-y-0.5 pl-6">{warnings.map((one) => <li key={one}>{one}</li>)}</ul>
    </section>
  )
}

function Lines({ says, lines, gone }: { says: string; lines: string[]; gone?: boolean }) {
  if (lines.length === 0) return null
  return (
    <div className={cn('text-xs', gone ? 'text-muted-foreground' : 'text-foreground')}>
      <span className="font-medium">{says}: </span>{lines.join('. ')}
    </div>
  )
}

function OneChange({ change }: { change: Change }) {
  const look = CHANGES[change.what === 'same' ? 'changed' : change.what]
  return (
    <li className="space-y-0.5 py-2">
      <p className="flex flex-wrap items-center gap-2 text-sm font-medium text-foreground">
        <span className={cn('rounded-full px-2 py-0.5 text-[11px]', look.tag)}>{look.says}</span>{change.title}
      </p>
      <Lines says={change.what === 'gone' ? 'It said' : 'Before'} lines={change.was} gone />
      <Lines says={change.what === 'new' ? 'It says' : 'Now'} lines={change.now} />
    </li>
  )
}

/** What is different, in words. ``most``: how many are shown, with the count of the rest. */
export function Changes({ changes, most = changes.length }: { changes: Change[]; most?: number }) {
  const rest = changes.length - most
  return (
    <ul aria-label="What changes" className="divide-y divide-border">
      {changes.slice(0, most).map((change, at) => <OneChange key={at} change={change} />)}
      {rest > 0 && <li className="py-2 text-xs text-muted-foreground">And {rest} more. Open it to see them all.</li>}
    </ul>
  )
}

/** Save it, or throw it away. Once it is closed, what became of it. */
export function DraftEnd({ draft, onSaved, onGone }: { draft: Draft; onSaved?: (workflow: string) => void; onGone?: () => void }) {
  const canAct = useCanAct()
  const [sure, setSure] = useState(false)
  const save = useSaveDraft(draft.id)
  const drop = useThrowDraftAway(draft.id)
  const failed = save.error ?? drop.error
  if (draft.closed) {
    const next = draft.replaced_by ? workflowDraftHref(draft.replaced_by) : draft.saved_version && draft.definition_id ? workflowHref(draft.definition_id) : null
    return (
      <p role="status" className="text-sm text-muted-foreground">
        {draft.closed}{next && <> <Link href={next as any} className="font-medium text-foreground underline underline-offset-2">Open it</Link></>}
      </p>
    )
  }
  const late = draft.out_of_date != null && (
    <p role="status" className="text-sm text-foreground">Version {draft.out_of_date} was saved after this was made, so it cannot be saved. Ask Auto to make it again on the latest version.</p>
  )
  if (!canAct) return late || <p className="text-sm text-muted-foreground">Someone who may change workflows can save it.</p>
  const busy = save.isLoading || drop.isLoading
  return (
    <div className="space-y-2">
      {late}
      <div className="flex flex-wrap gap-2">
        {!late && (
          <Button size="sm" disabled={busy} onClick={() => save.mutate(undefined, { onSuccess: (saved) => onSaved?.(saved.id) })}>
            {save.isLoading ? 'Saving…' : draft.based_on ? `Save as version ${draft.based_on + 1}` : 'Save'}
          </Button>
        )}
        {sure ? (
          <>
            <Button size="sm" variant="destructive" disabled={busy} onClick={() => drop.mutate(undefined, { onSuccess: onGone })}>Yes, throw it away</Button>
            <Button size="sm" variant="outline" disabled={busy} onClick={() => setSure(false)}>Keep it</Button>
          </>
        ) : <Button size="sm" variant="outline" disabled={busy} onClick={() => setSure(true)}>Throw away</Button>}
      </div>
      <ErrorNote error={failureOf(failed)} className="text-sm" />
    </div>
  )
}

/** The changes that wait for someone to look at them. */
export function DraftRows({ drafts }: { drafts: DraftRow[] }) {
  return (
    <ul aria-label="Waiting to be saved" className="divide-y divide-border rounded-xl border border-border bg-card">
      {drafts.map((one) => (
        <li key={one.id}>
          <Link href={workflowDraftHref(one.id) as any} className="flex items-start gap-2 px-4 py-3 text-sm hover:bg-secondary/50 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring">
            <FileEdit className="mt-0.5 h-4 w-4 shrink-0 text-muted-foreground" aria-hidden="true" />
            <span className="min-w-0 break-words text-foreground">
              {one.definition_id ? `A change to “${one.title}”` : `A new workflow: “${one.title}”`}{one.note && `: ${one.note}`}
              <span className="block text-xs text-muted-foreground">{one.by_auto ? 'Written by Auto' : 'Made on the picture'}, {formatRelative(one.created_at)}. Not saved yet.</span>
            </span>
          </Link>
        </li>
      ))}
    </ul>
  )
}
