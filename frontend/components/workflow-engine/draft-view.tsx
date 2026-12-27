'use client'

import { useRouter } from 'next/navigation'
import { AlertTriangle } from 'lucide-react'

import { ErrorState, LoadingState } from '@/components/shared'
import { lookOfChange } from '@/components/workflow-map/looks'
import { useWorkflowDraft } from '@/hooks/use-workflows-api'
import { formatRelative } from '@/lib/format-relative'
import { workflowHref, WORKFLOWS_HREF } from '@/lib/workflow-links'
import type { Draft } from '@/types/workflows'
import { BackToWorkflows } from './back'
import { Changes, DraftEnd, HowItStarts, Warnings } from './draft-parts'
import { EditablePicture } from './editable-picture'

function Head({ draft }: { draft: Draft }) {
  return (
    <header className="space-y-1">
      <h2 className="break-words text-xl font-semibold text-foreground">{draft.definition_id ? `A change to “${draft.title}”` : `A new workflow: “${draft.title}”`}</h2>
      <p className="text-sm text-muted-foreground">
        {draft.note && `${draft.note}. `}{draft.by_auto ? 'Written by Auto' : 'Made on the picture'}{draft.made_for && ` for ${draft.made_for}`}, {formatRelative(draft.created_at)}.
        {draft.based_on && ` It changes version ${draft.based_on}.`}
      </p>
    </header>
  )
}

/** A proposed change: what asks for less, what is different, and the picture of both. Nothing runs from it until it is saved. */
export function DraftView({ id }: { id: string }) {
  const router = useRouter()
  const { data: draft, isLoading, error, refetch } = useWorkflowDraft(id)
  if (isLoading) return <LoadingState />
  if (!draft) return <><BackToWorkflows /><ErrorState error={error} onRetry={() => void refetch()} /></>
  const open = !draft.closed && !draft.out_of_date
  return (
    <div className="space-y-5">
      <BackToWorkflows />
      <Head draft={draft} />
      <Warnings draft={draft} />
      {draft.approval_warnings && draft.approval_warnings.length > 0 && (
        <section aria-label="Approval independence warnings" className="space-y-1 rounded-lg border border-warning bg-warning/10 p-3 text-sm text-foreground">
          <p className="flex items-center gap-1.5 font-medium"><AlertTriangle className="h-4 w-4 text-warning" aria-hidden="true" />Check approvals before saving</p>
          <ul className="list-disc space-y-0.5 pl-6">{draft.approval_warnings.map((one) => <li key={one}>{one}</li>)}</ul>
        </section>
      )}
      <HowItStarts picture={draft.picture} />
      {draft.changes.length > 0 && <section className="rounded-xl border border-border bg-card px-4 py-1"><Changes changes={draft.changes} /></section>}
      <DraftEnd
        draft={draft} onSaved={(workflow) => router.push(workflowHref(workflow) as any)}
        onGone={() => router.push((draft.definition_id ? workflowHref(draft.definition_id) : WORKFLOWS_HREF) as any)}
      />
      <EditablePicture source={draft.source} picture={draft.picture} look={(card) => lookOfChange(card.state)} edits={draft.edits} from={open ? { draft: draft.id } : null} />
    </div>
  )
}
