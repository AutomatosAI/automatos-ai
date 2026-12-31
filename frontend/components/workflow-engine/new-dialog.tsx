'use client'

import { useState } from 'react'
import { useRouter } from 'next/navigation'

import { Button } from '@/components/ui/button'
import { Dialog, DialogContent, DialogDescription, DialogFooter, DialogHeader, DialogTitle } from '@/components/ui/dialog'
import { useAgents } from '@/hooks/use-agent-api'
import { useCreateWorkflow } from '@/hooks/use-workflows-api'
import { workflowHref } from '@/lib/workflow-links'
import type { Example } from '@/types/workflows'
import { FileEditor, useIsGood } from './file-editor'
import { ErrorNote } from '@/components/shared'
import { failureOf } from './say'

/** The file with another agent in the steps that name ``was``. The name is quoted, so it may have any sign in it. */
export function withAgent(source: string, was: string, now: string): string {
  const named = new Set([was, JSON.stringify(was), `'${was}'`])
  return source.replace(/^(\s*(?:- )?agent:[ \t]*)(.*?)[ \t]*$/gm, (line, key: string, name: string) => (named.has(name) ? key + JSON.stringify(now) : line))
}

function AgentChoice({ was, onChoose }: { was: string; onChoose: (now: string) => void }) {
  const { data: agents = [] } = useAgents()
  return (
    <label className="flex flex-wrap items-center gap-2 text-sm">
      <span>Who does the work of “{was}”?</span>
      <select
        className="h-9 rounded-md border border-input bg-background px-2 text-sm" defaultValue=""
        onChange={(event) => onChoose(event.target.value)}
      >
        <option value="" disabled>Choose an agent…</option>
        {agents.map((agent: { id: number; name: string }) => <option key={agent.id} value={agent.name}>{agent.name}</option>)}
      </select>
    </label>
  )
}

export function NewWorkflowDialog({ example, onClose }: { example: Example | null; onClose: () => void }) {
  const router = useRouter()
  const create = useCreateWorkflow()
  const [source, setSource] = useState(example?.source ?? '')
  // Which agent stands now for each one the example names.
  const [chosen, setChosen] = useState<Record<string, string>>({})
  const good = useIsGood(source)

  const choose = (was: string, now: string) => {
    setSource(withAgent(source, chosen[was] ?? was, now))
    setChosen({ ...chosen, [was]: now })
  }

  return (
    <Dialog open onOpenChange={(open) => !open && onClose()}>
      <DialogContent className="max-h-[92vh] max-w-6xl overflow-y-auto">
        <DialogHeader>
          <DialogTitle>{example ? example.title : 'New workflow'}</DialogTitle>
          <DialogDescription>
            {example ? example.for : 'Paste or write its file. The picture beside it says what the file does.'} Nothing runs until you start it.
          </DialogDescription>
        </DialogHeader>
        {example?.agents.map((was) => <AgentChoice key={was} was={was} onChoose={(now) => choose(was, now)} />)}
        <FileEditor source={source} onChange={setSource} />
        <ErrorNote error={failureOf(create.error)} className="text-sm" />
        <DialogFooter>
          <Button variant="outline" onClick={onClose}>Cancel</Button>
          <Button
            disabled={!good || create.isLoading}
            onClick={() => create.mutate({ source }, { onSuccess: (saved) => router.push(workflowHref(saved.id) as any) })}
          >
            {create.isLoading ? 'Saving…' : 'Save'}
          </Button>
        </DialogFooter>
      </DialogContent>
    </Dialog>
  )
}
