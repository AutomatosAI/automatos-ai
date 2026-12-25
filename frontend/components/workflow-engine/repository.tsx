'use client'

/** PRD-320 US-405: a team keeps its workflows in its own repository. A person looks at what changed there, and loads it. */
import { useId, useState } from 'react'
import Link from 'next/link'

import { useCanAct } from '@/components/command-center/use-can-act'
import { Button } from '@/components/ui/button'
import { Dialog, DialogContent, DialogDescription, DialogFooter, DialogHeader, DialogTitle } from '@/components/ui/dialog'
import { Input } from '@/components/ui/input'
import { Label } from '@/components/ui/label'
import { useKeepWorkflowsIn, useLoadFromRepository, useLookInRepository, useWorkflowRepository } from '@/hooks/use-workflows-api'
import { workflowHref } from '@/lib/workflow-links'
import type { Loaded, LoadedFile, Repository } from '@/types/workflows'
import { failureOf } from './say'

const SHORT = 12

function sayFile({ path, name, result, version, error, line }: LoadedFile): string {
  if (error) return `${path}${line ? `, line ${line}` : ''}: ${error}`
  if (result === 'new') return `${path}: a new workflow, ${name}`
  if (result === 'changed') return `${path}: version ${version} of ${name}`
  return result === 'only here' ? `${name} is here and has no file there. It stays as it is` : `${path}: read, and nothing wrong with it`
}

/** What was loaded. A version that waits for a yes does not run yet, and here is where that is easily missed. */
function WhatItDid({ loaded }: { loaded: Loaded }) {
  return (
    <div role="status" className="space-y-2 text-sm text-foreground">
      <p>Commit {loaded.commit.slice(0, SHORT)} is loaded.</p>
      <ul className="list-disc space-y-1 pl-5">
        {loaded.files.filter((one) => one.id).map(({ id, name, version, waits, runs }) => (
          <li key={id} className="break-words">
            <Link className="underline underline-offset-2" href={workflowHref(id ?? '') as any}>{name}</Link>: version {version}
            {waits ? ` waits until somebody else says that it may run. ${runs ? `Version ${runs} runs until then` : 'Nothing runs until then'}` : ' runs from now on'}
          </li>
        ))}
      </ul>
    </div>
  )
}

function WhatItDoes({ looked, onLoad, loading }: { looked: Loaded; onLoad: () => void; loading: boolean }) {
  const news = looked.files.filter((one) => one.result === 'new' || one.result === 'changed').length
  const said = looked.good ? looked.files.filter((one) => one.result !== 'same') : looked.files.filter((one) => one.error)
  return (
    <div className="space-y-2 rounded-lg border border-border p-3 text-sm">
      <p className="font-medium text-foreground">
        {looked.good ? (news ? `Commit ${looked.commit.slice(0, SHORT)} would change this here:` : `Nothing to load: commit ${looked.commit.slice(0, SHORT)} says what is here already.`) : 'Nothing can be loaded until these files are right:'}
      </p>
      {said.length > 0 && <ul className="list-disc space-y-1 pl-5">{said.map((one) => <li key={one.path || one.name} className={`break-words ${one.error ? 'text-destructive' : 'text-foreground'}`}>{sayFile(one)}</li>)}</ul>}
      {looked.good && news > 0 && <Button size="sm" disabled={loading} onClick={onLoad}>{loading ? 'Loading…' : 'Load them'}</Button>}
    </div>
  )
}

function KeepInDialog({ onClose }: { onClose: () => void }) {
  const form = useId()
  const keep = useKeepWorkflowsIn()
  const [where, setWhere] = useState<Repository>({ repo: '', branch: 'main', folder: '' })
  const field = (name: keyof Repository, label: string, placeholder: string) => (
    <div className="space-y-1.5">
      <Label htmlFor={`${form}-${name}`}>{label}</Label>
      <Input id={`${form}-${name}`} value={where[name]} placeholder={placeholder} onChange={(event) => setWhere({ ...where, [name]: event.target.value })} />
    </div>
  )
  return (
    <Dialog open onOpenChange={(open) => !open && onClose()}>
      <DialogContent className="max-h-[92vh] max-w-lg overflow-y-auto">
        <DialogHeader>
          <DialogTitle>Keep your workflows in a repository</DialogTitle>
          <DialogDescription>From then on the files are changed there, and this page and Auto only read them. Nothing is loaded by itself: a person looks at what changed, and loads it.</DialogDescription>
        </DialogHeader>
        <div className="space-y-4">
          {field('repo', 'Repository on GitHub', 'acme/operations')}
          {field('branch', 'Branch', 'main')}
          {field('folder', 'Folder. Leave it empty for all of the repository', 'workflows')}
        </div>
        {keep.isError && <p role="alert" className="text-sm text-destructive">{failureOf(keep.error)}</p>}
        <DialogFooter>
          <Button variant="outline" onClick={onClose}>Cancel</Button>
          <Button disabled={!where.repo.trim() || !where.branch.trim() || keep.isLoading} onClick={() => keep.mutate(where, { onSuccess: onClose })}>{keep.isLoading ? 'Saving…' : 'Keep them there'}</Button>
        </DialogFooter>
      </DialogContent>
    </Dialog>
  )
}

function InARepository({ where, may }: { where: Repository; may: boolean }) {
  const canAct = useCanAct()
  const look = useLookInRepository()
  const load = useLoadFromRepository()
  const keep = useKeepWorkflowsIn()
  const failed = look.error ?? load.error ?? keep.error
  const lookAgain = () => {
    load.reset()
    look.mutate()
  }
  return (
    <>
      <p className="break-words text-sm text-foreground">They are kept in {where.repo}, on the branch {where.branch}{where.folder && `, in the folder ${where.folder}`}. Change a file there, and then load it here.</p>
      {canAct && (
        <div className="flex flex-wrap gap-2">
          <Button size="sm" variant="outline" disabled={look.isLoading} onClick={lookAgain}>{look.isLoading ? 'Looking…' : 'See what changed there'}</Button>
          {may && <Button size="sm" variant="outline" disabled={keep.isLoading} onClick={() => keep.mutate(null)}>Change them here again</Button>}
        </div>
      )}
      {look.data && !load.data?.saved && <WhatItDoes looked={load.data ?? look.data} loading={load.isLoading} onLoad={() => load.mutate(look.data.commit)} />}
      {load.data?.saved && <WhatItDid loaded={load.data} />}
      {failed != null && <p role="alert" className="text-sm text-destructive">{failureOf(failed)}</p>}
    </>
  )
}

/** Where the files are kept. Only somebody who manages the workspace sees it while that is here. */
export function WhereTheyAreKept() {
  const canAct = useCanAct()
  const { data, isError } = useWorkflowRepository()
  const [asking, setAsking] = useState(false)
  if (isError) return <p role="alert" className="text-sm text-destructive">Where the workflow files are kept could not be loaded. Try again shortly.</p>
  const may = canAct && data?.may === true
  if (!data || (!data.repository && !may)) return null
  return (
    <section aria-label="Where the files are kept" className="space-y-2">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <h3 className="text-sm font-semibold text-foreground">Where the files are kept</h3>
        {!data.repository && <Button size="sm" variant="outline" onClick={() => setAsking(true)}>Keep them in a repository</Button>}
      </div>
      {data.repository ? <InARepository where={data.repository} may={may} /> : (
        <p className="text-sm text-muted-foreground">Here. A team that reviews its setup in GitHub can keep the files there instead, and load them from it.</p>
      )}
      {asking && <KeepInDialog onClose={() => setAsking(false)} />}
    </section>
  )
}
