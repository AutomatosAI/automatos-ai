'use client'

import { useRef, useState, type ChangeEvent } from 'react'
import { Network } from 'lucide-react'

import { DeleteConfirmation } from '@/components/shared/delete-confirmation'
import { Checkbox } from '@/components/ui/checkbox'
import { Label } from '@/components/ui/label'

import { IMPORT_GRAPH } from './copy'
import { HeadButton } from './head-button'
import { useGraphImport } from './use-graph-import'

const GRAPH_FILE_SUFFIX = '.json'
const KEEP_BOX = 'import-graph-keep'

interface ImportQuestionProps {
  readonly file: File
  readonly onClose: () => void
  readonly onImport: (file: File, merge: boolean) => Promise<void>
}

/** What is asked before a file takes the place of the graph the agents search, or is added to it. */
function ImportQuestion({ file, onClose, onImport }: ImportQuestionProps) {
  const [keep, setKeep] = useState(false)
  return (
    <DeleteConfirmation
      open
      onOpenChange={(next) => !next && onClose()}
      title={`Import ${file.name}?`}
      description={keep ? 'It is added to the Knowledge Graph your agents search.' : 'It replaces the Knowledge Graph your agents search.'}
      confirmLabel={keep ? 'Add to the graph' : 'Replace the graph'}
      destructive={!keep}
      onConfirm={() => onImport(file, keep)}
    >
      <div className="flex items-start gap-2">
        <Checkbox id={KEEP_BOX} checked={keep} onCheckedChange={(on) => setKeep(on === true)} />
        <Label htmlFor={KEEP_BOX} className="text-sm leading-5">Keep the graph there is now, and add this one to it.</Label>
      </div>
    </DeleteConfirmation>
  )
}

/** Sends a chosen graph file to the Knowledge Graph, once the person has said what becomes of the graph there is. */
export function ImportGraph() {
  const graphFileRef = useRef<HTMLInputElement>(null)
  const [chosen, setChosen] = useState<File | null>(null)
  const { importing, importGraph } = useGraphImport()

  const choose = (event: ChangeEvent<HTMLInputElement>) => {
    const file = event.target.files?.[0]
    if (file?.name.endsWith(GRAPH_FILE_SUFFIX)) setChosen(file)
    // Emptied, so the same file can be chosen again.
    if (graphFileRef.current) graphFileRef.current.value = ''
  }

  return (
    <>
      <input ref={graphFileRef} type="file" accept={GRAPH_FILE_SUFFIX} aria-label="Graph file" onChange={choose} className="hidden" />
      <HeadButton icon={Network} label={IMPORT_GRAPH} busyLabel="Importing..." busy={importing} onClick={() => graphFileRef.current?.click()} />
      {chosen && <ImportQuestion file={chosen} onClose={() => setChosen(null)} onImport={importGraph} />}
    </>
  )
}
