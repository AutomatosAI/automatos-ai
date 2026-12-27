'use client'

import { useState } from 'react'
import { AlertTriangle, Play } from 'lucide-react'

import { useCanAct } from '@/components/command-center/use-can-act'
import { ErrorState, LoadingState } from '@/components/shared'
import { Button } from '@/components/ui/button'
import { Tabs, TabsContent, TabsList, TabsTrigger } from '@/components/ui/tabs'
import { Parts } from '@/components/workflow-map/parts'
import { useArchiveWorkflow, useSaveVersion, useWorkflow, useWorkflowRuns } from '@/hooks/use-workflows-api'
import type { Workflow } from '@/types/workflows'
import { BackToWorkflows } from './back'
import { StartsByItself } from './by-itself'
import { DraftRows, FilledIn } from './draft-parts'
import { EditablePicture } from './editable-picture'
import { FileEditor, useIsGood } from './file-editor'
import { RunRows } from './run-rows'
import { failureOf, sayTime } from './say'
import { StartDialog } from './start-dialog'
import { WaitingForAYes } from './waiting-version'

/** The file. The latest version can be changed and saved as the next one. */
function FileTab({ workflow, onSaved }: { workflow: Workflow; onSaved: () => void }) {
  const save = useSaveVersion(workflow.id)
  const [source, setSource] = useState(workflow.source)
  const good = useIsGood(source)
  const changeable = useCanAct() && workflow.version === workflow.latest_version && !workflow.archived && !workflow.kept_elsewhere
  if (!changeable) return <pre className="overflow-x-auto rounded-xl border border-border bg-card p-4 text-xs leading-relaxed">{workflow.source}</pre>
  const changed = source !== workflow.source
  return (
    <div className="space-y-3">
      <FileEditor source={source} onChange={setSource} />
      {save.isError && <p role="alert" className="text-sm text-destructive">{failureOf(save.error)}</p>}
      <div className="flex gap-2">
        <Button
          disabled={!changed || !good || save.isLoading}
          onClick={() => save.mutate({ source, based_on: workflow.version }, { onSuccess: onSaved })}
        >
          {save.isLoading ? 'Saving…' : `Save as version ${workflow.latest_version + 1}`}
        </Button>
        {changed && <Button variant="outline" onClick={() => setSource(workflow.source)}>Undo my changes</Button>}
      </div>
    </div>
  )
}

function Versions({ workflow, onOpen }: { workflow: Workflow; onOpen: (version: number) => void }) {
  return (
    <ul className="divide-y divide-border rounded-xl border border-border bg-card">
      {workflow.versions.map(({ version, note, saved_at, saved_by, waits, let_run_by }) => (
        <li key={version} className="flex flex-wrap items-center justify-between gap-2 px-4 py-3 text-sm">
          <span>
            Version {version}{note && `: ${note}`}
            <span className="block text-xs text-muted-foreground">{sayTime(saved_at)}{saved_by && `, by ${saved_by}`}{let_run_by && `. ${let_run_by} said that it may run`}{waits && '. Waits for a yes before it can run'}</span>
          </span>
          {version === workflow.version ? <span className="text-xs text-muted-foreground">Shown now</span> : (
            <Button size="sm" variant="outline" onClick={() => onOpen(version)}>Show version {version}</Button>
          )}
        </li>
      ))}
    </ul>
  )
}

function Runs({ workflow }: { workflow: string }) {
  const open = useWorkflowRuns('open', workflow)
  const ended = useWorkflowRuns('ended', workflow)
  if (open.isLoading || ended.isLoading) return <LoadingState />
  if (open.isError || ended.isError) return <ErrorState error={open.error ?? ended.error} />
  const runs = [...open.data.runs, ...ended.data.runs]
  return runs.length ? <RunRows runs={runs} label="Runs" /> : <p className="text-sm text-muted-foreground">It has not run yet.</p>
}

function Head({ workflow, onStart }: { workflow: Workflow; onStart: () => void }) {
  const canAct = useCanAct()
  const archive = useArchiveWorkflow(workflow.id)
  const old = workflow.version !== workflow.latest_version
  const { about, facts, starts, given } = workflow.picture.head
  return (
    <header className="flex flex-wrap items-start justify-between gap-3">
      <div className="min-w-0 space-y-1">
        <h2 className="break-words text-xl font-semibold text-foreground">{workflow.title}</h2>
        <p className="text-sm text-muted-foreground">
          {starts}. Version {workflow.version}{old && `, and the latest is ${workflow.latest_version}`}{workflow.archived && ', archived'}. Each run is about <Parts parts={about} />
        </p>
        {facts.length > 0 && <p className="text-sm text-muted-foreground">It asks for {facts.map((one) => `${one.label} (${one.says})`).join(', ')}.</p>}
        <FilledIn given={given} />
        {workflow.module_is_off ? <p className="text-sm text-foreground">{workflow.module_is_off}</p> : workflow.kept_elsewhere && <p className="text-sm text-muted-foreground">{workflow.kept_elsewhere}</p>}
        {archive.isError && <p role="alert" className="text-sm text-destructive">{failureOf(archive.error)}</p>}
      </div>
      {canAct && (
        <div className="flex gap-2">
          <Button variant="outline" disabled={archive.isLoading} onClick={() => archive.mutate(!workflow.archived)}>{workflow.archived ? 'Restore' : 'Archive'}</Button>
          {!workflow.archived && !workflow.module_is_off && workflow.runs_version && <Button onClick={onStart}><Play className="mr-1.5 h-4 w-4" aria-hidden="true" />Start</Button>}
        </div>
      )}
    </header>
  )
}

/** One workflow: its picture, its file, its versions and its runs. */
export function WorkflowView({ id }: { id: string }) {
  const [version, setVersion] = useState<number>()
  const [tab, setTab] = useState('picture')
  const [starting, setStarting] = useState(false)
  const { data: workflow, isLoading, error, refetch } = useWorkflow(id, version)
  const show = (one?: number) => {
    setVersion(one)
    setTab('picture')
  }
  if (isLoading) return <LoadingState />
  if (!workflow) return <><BackToWorkflows /><ErrorState error={error} onRetry={() => void refetch()} /></>
  return (
    <div className="space-y-5">
      <BackToWorkflows />
      <Head workflow={workflow} onStart={() => setStarting(true)} />
      {workflow.approval_warnings && workflow.approval_warnings.length > 0 && !workflow.archived && (
        <section aria-label="Approval independence warnings" className="space-y-1 rounded-lg border border-warning bg-warning/10 p-3 text-sm text-foreground">
          <p className="flex items-center gap-1.5 font-medium"><AlertTriangle className="h-4 w-4 text-warning" aria-hidden="true" />Check approvals before running</p>
          <ul className="list-disc space-y-0.5 pl-6">{workflow.approval_warnings.map((one) => <li key={one}>{one}</li>)}</ul>
        </section>
      )}
      {workflow.waiting && !workflow.archived && <WaitingForAYes workflow={workflow} waiting={workflow.waiting} />}
      {workflow.by_itself && !workflow.archived && <StartsByItself workflow={workflow} itself={workflow.by_itself} />}
      {workflow.drafts.length > 0 && <DraftRows drafts={workflow.drafts} />}
      <Tabs value={tab} onValueChange={setTab} className="space-y-4">
        <TabsList>
          <TabsTrigger value="picture">Picture</TabsTrigger>
          <TabsTrigger value="runs">Runs</TabsTrigger>
          <TabsTrigger value="versions">Versions</TabsTrigger>
          <TabsTrigger value="file">File</TabsTrigger>
        </TabsList>
        <TabsContent value="picture">
          <EditablePicture
            key={workflow.version} source={workflow.source} picture={workflow.picture} edits={workflow.edits}
            from={workflow.archived || workflow.kept_elsewhere || workflow.version !== workflow.latest_version ? null : { workflow: id, based_on: workflow.version }}
          />
        </TabsContent>
        <TabsContent value="runs"><Runs workflow={id} /></TabsContent>
        <TabsContent value="versions"><Versions workflow={workflow} onOpen={show} /></TabsContent>
        <TabsContent value="file"><FileTab key={workflow.version} workflow={workflow} onSaved={() => show()} /></TabsContent>
      </Tabs>
      {starting && <StartDialog workflow={workflow} onClose={() => setStarting(false)} />}
    </div>
  )
}
