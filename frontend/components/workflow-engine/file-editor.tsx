'use client'

import { useDeferredValue } from 'react'

import { WorkflowMap } from '@/components/workflow-map/workflow-map'
import { Textarea } from '@/components/ui/textarea'
import { useDrawnFile } from '@/hooks/use-workflows-api'
import { ErrorDetails } from '@/components/shared'
import { failureOf } from './say'

export interface FileEditorProps {
  source: string
  onChange: (source: string) => void
}

/** The file, and beside it the picture of what it says, or what is wrong with it. */
export function FileEditor({ source, onChange }: FileEditorProps) {
  const drawn = useDrawnFile(useDeferredValue(source))
  const problem = drawn.data?.problem
  return (
    <div className="grid min-h-0 gap-4 lg:grid-cols-2">
      <div className="space-y-2">
        <Textarea
          aria-label="The workflow's file" value={source} onChange={(event) => onChange(event.target.value)} spellCheck={false}
          className="h-72 resize-y whitespace-pre font-mono text-xs leading-relaxed lg:h-[55vh]"
        />
        <p role="status" className="text-sm text-foreground">
          {drawn.isError ? failureOf(drawn.error)?.message : problem ? `This cannot be saved yet: ${problem.message}` : null}
        </p>
        <ErrorDetails details={failureOf(drawn.error)?.details} />
      </div>
      <section aria-label="What it does" className="max-h-[60vh] overflow-y-auto rounded-xl border border-border bg-background p-4">
        {drawn.data?.picture ? <WorkflowMap picture={drawn.data.picture} /> : <p className="text-sm text-muted-foreground">Its picture appears here once the file is right.</p>}
      </section>
    </div>
  )
}

/** Whether what is on screen may be saved. */
export function useIsGood(source: string): boolean {
  return Boolean(useDrawnFile(source).data?.picture)
}
