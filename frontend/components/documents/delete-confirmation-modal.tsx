'use client'

/**
 * PRD-315 8.5: what is asked before a document is deleted from the Knowledge Base. Besides a yes or no it shows what
 * goes with the document (GET /api/documents/{id}/delete-impact), and has two boxes to tick before Delete works.
 * `onConfirm` rejects when the server refused, after saying so, which keeps the question open to try again.
 */
import { useEffect, useState } from 'react'

import { DeleteConfirmation } from '@/components/shared/delete-confirmation'
import { FigureLine, type Figure } from '@/components/shared/figure-line'
import { Checkbox } from '@/components/ui/checkbox'
import { Label } from '@/components/ui/label'
import { apiClient } from '@/lib/api-client'

const DELETE_LINE =
  'The document, and everything read from it, is taken out of your knowledge, and agents can no longer find it. This cannot be undone.'
const TICKS = ['I understand what is deleted with it.', 'I understand that this cannot be undone.'] as const

interface DeleteImpact {
  readonly vector_chunks: number
  readonly embeddings: number
  /** How many times it was used. */
  readonly references: number
  readonly storage_freed: string
  /** What uses it, by name. The server names none yet. */
  readonly workflows_affected?: readonly string[]
  readonly dependencies?: ReadonlyArray<{ readonly type: string; readonly name: string; readonly impact: string }>
}

interface DeleteConfirmationModalProps {
  readonly documentId: number | null
  readonly filename: string
  readonly open: boolean
  readonly onClose: () => void
  readonly onConfirm: (documentId: number) => Promise<void>
}

/** What goes with the document: undefined while it is read, null when it could not be. */
function useDeleteImpact(documentId: number): DeleteImpact | null | undefined {
  const [impact, setImpact] = useState<DeleteImpact | null>()
  useEffect(() => {
    let current = true
    apiClient
      .request<DeleteImpact>(`/api/documents/${documentId}/delete-impact`)
      .then((answer) => { if (current) setImpact(answer) })
      .catch((error: unknown) => {
        console.warn('Could not load what goes with the document:', error)
        if (current) setImpact(null)
      })
    return () => { current = false }
  }, [documentId])
  return impact
}

function impactFigures(impact: DeleteImpact): Figure[] {
  return [
    { value: impact.vector_chunks.toLocaleString(), words: impact.vector_chunks === 1 ? 'chunk' : 'chunks' },
    { value: impact.embeddings.toLocaleString(), words: impact.embeddings === 1 ? 'embedding' : 'embeddings' },
    { value: impact.references.toLocaleString(), words: impact.references === 1 ? 'use so far' : 'uses so far' },
    { value: impact.storage_freed, words: 'freed' },
  ]
}

/** What uses the document, by name; nothing when nothing does. */
function UsedBy({ impact }: { readonly impact: DeleteImpact }) {
  const names = [
    ...(impact.workflows_affected ?? []),
    ...(impact.dependencies ?? []).map((each) => `${each.name} (${each.type}, ${each.impact} impact)`),
  ]
  if (names.length === 0) return null
  return (
    <div className="space-y-1 text-sm">
      <p className="m-0 font-medium text-foreground">Used by</p>
      <ul className="m-0 max-h-40 list-disc overflow-y-auto pl-5 text-muted-foreground">
        {names.map((name) => <li key={name}>{name}</li>)}
      </ul>
    </div>
  )
}

function Impact({ documentId }: { readonly documentId: number }) {
  const impact = useDeleteImpact(documentId)
  if (impact === undefined) return <p role="status" className="m-0 text-sm text-muted-foreground">Counting what goes with it…</p>
  if (impact === null) return <p className="m-0 text-sm text-muted-foreground">What goes with it could not be counted.</p>
  return (
    <>
      <FigureLine label="What goes with it" figures={impactFigures(impact)} />
      <UsedBy impact={impact} />
    </>
  )
}

type QuestionProps = Omit<DeleteConfirmationModalProps, 'documentId' | 'open'> & { readonly documentId: number }

function DeleteDocumentQuestion({ documentId, filename, onClose, onConfirm }: QuestionProps) {
  const [ticked, setTicked] = useState<readonly string[]>([])
  const tick = (words: string, on: boolean) => setTicked((now) => (on ? [...now, words] : now.filter((each) => each !== words)))
  return (
    <DeleteConfirmation
      open
      onOpenChange={(next) => !next && onClose()}
      title={`Delete the document ${filename}?`}
      description={DELETE_LINE}
      confirmDisabled={ticked.length < TICKS.length}
      onConfirm={() => onConfirm(documentId)}
    >
      <Impact documentId={documentId} />
      <div className="space-y-3">
        {TICKS.map((words, index) => (
          <div key={words} className="flex items-start gap-2">
            <Checkbox id={`delete-document-${index}`} checked={ticked.includes(words)} onCheckedChange={(on) => tick(words, on === true)} />
            <Label htmlFor={`delete-document-${index}`} className="text-sm leading-5">{words}</Label>
          </div>
        ))}
      </div>
    </DeleteConfirmation>
  )
}

/** Drawn anew for each document, so the boxes start unticked. */
export function DeleteConfirmationModal({ documentId, open, ...question }: DeleteConfirmationModalProps) {
  if (!open || documentId === null) return null
  return <DeleteDocumentQuestion key={documentId} documentId={documentId} {...question} />
}
