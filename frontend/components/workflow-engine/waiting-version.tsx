'use client'

import { useCanAct } from '@/components/command-center/use-can-act'
import { Button } from '@/components/ui/button'
import { useLetRun } from '@/hooks/use-workflows-api'
import type { WaitingVersion, Workflow } from '@/types/workflows'
import { Changes, Warnings } from './draft-parts'
import { ErrorNote } from '@/components/shared'
import { failureOf } from './say'

/** Who has to say it, for somebody whose yes does not count or who is on their own here. */
function sayWho({ may, why_not, alone }: WaitingVersion): string {
  if (!may) return `${why_not}.`
  return alone ? 'You are the only one here who may change workflows, so you say it yourself. The record shows that you did it alone.' : 'Look at the picture first. Your name goes on the record.'
}

/** PRD-320 US-307: a version that changes something outside, before a second person says that it may run. */
export function WaitingForAYes({ workflow, waiting }: { workflow: Workflow; waiting: WaitingVersion }) {
  const canAct = useCanAct()
  const letRun = useLetRun(workflow.id)
  const { version, runs_version: runs } = workflow
  return (
    <section aria-label={`Version ${version} waits for a yes`} className="space-y-3 rounded-xl border border-border bg-card p-4">
      <div className="space-y-1 text-sm">
        <h3 className="font-semibold text-foreground">Version {version} cannot run yet</h3>
        <p className="text-foreground">
          It can change something outside, or takes the place of a version that can. {waiting.written_by} wrote it.{' '}
          {waiting.said_yes ? `${waiting.said_yes} said yes. Someone else has to as well. ` : !waiting.alone && 'Someone else has to say that it may run. '}
          {runs ? `Until then, version ${runs} runs.` : 'Until then, nothing runs.'}
        </p>
        <p className="text-muted-foreground">{sayWho(waiting)}</p>
      </div>
      <Warnings draft={{ warnings: waiting.warnings, definition_id: waiting.since ? workflow.id : null }} />
      {waiting.since !== null && waiting.changes.length > 0 && (
        <div>
          <p className="text-sm font-medium text-foreground">What it changes in version {waiting.since}</p>
          <Changes changes={waiting.changes} />
        </div>
      )}
      {canAct && waiting.may && (
        <Button disabled={letRun.isLoading} onClick={() => letRun.mutate(version)}>{letRun.isLoading ? 'Saving…' : `Let version ${version} run`}</Button>
      )}
      <ErrorNote error={failureOf(letRun.error)} className="text-sm" />
    </section>
  )
}
