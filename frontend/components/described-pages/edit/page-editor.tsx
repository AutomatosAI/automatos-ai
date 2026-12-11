'use client'

/**
 * PRD-288 Wave 3 (§11.7), on PRD-300's message (US-221): the page editor, a dialog that works on a COPY of the
 * page's A2UI message held in state. It lists the page's parts in order with the controls of each, offers "Add to this
 * page", and saves the whole document as the workspace's version. A refusal (422, 409) shows the
 * server's sentence and the editor stays open with everything the person did.
 */
import { useState } from 'react'

import { Button } from '@/components/ui/button'
import { Dialog, DialogContent, DialogDescription, DialogFooter, DialogHeader, DialogTitle } from '@/components/ui/dialog'
import { Input } from '@/components/ui/input'
import { useSaveModulePageVersion } from '@/hooks/use-module-page-edit'
import type { PageMessage } from '@/lib/dashboards/types'
import { hasEmptyText, sameMessage } from '@/lib/described-pages/edit/page-edits'
import { outline, removeModulePart } from '@/lib/described-pages/edit/page-tree'
import {
  CANCEL,
  EDITOR_HINT,
  EMPTY_TEXT_SENTENCE,
  EDITOR_TITLE,
  NEEDS_APPROVAL_NOTICE,
  NOTE_LABEL,
  NOTE_MAX_LENGTH,
  SAVE_VERSION,
} from '@/lib/described-pages/edit/labels'
import { withoutLock } from '@/lib/described-pages/record-parts'
import type { ModulePageAnswer, RecordsAnswer } from '@/lib/described-pages/types'
import { themeErrorMessage } from '@/lib/theme-host/api'

import { AddComponent } from './add-component'
import type { ApplyEdit } from './edit-types'
import { EditorRow } from './editor-rows'

interface PageEditorProps {
  readonly moduleId: string
  readonly answer: ModulePageAnswer
  readonly records: RecordsAnswer | undefined
  readonly onClose: () => void
}

const NO_TYPES: RecordsAnswer['types'] = []

export function PageEditor({ moduleId, answer, records, onClose }: PageEditorProps) {
  const [draft, setDraft] = useState<PageMessage>(() => withoutLock(answer.document))
  const [note, setNote] = useState('')
  const [problem, setProblem] = useState<string | null>(null)
  const save = useSaveModulePageVersion(moduleId, answer.page.id)
  const types = records?.types ?? NO_TYPES
  const emptyText = hasEmptyText(draft)
  const unchanged = sameMessage(draft, withoutLock(answer.document))
  const apply: ApplyEdit = (edit) => {
    const result = edit(draft)
    setProblem(result.refused)
    if (result.refused === null) setDraft(result.message)
  }
  const remove = (id: string) => apply((message) => removeModulePart(message, id))
  const submit = async () => {
    setProblem(null)
    try {
      await save.mutateAsync({ document: draft, note: note.trim() === '' ? undefined : note.trim() })
      onClose()
    } catch (error) {
      setProblem(themeErrorMessage(error))
    }
  }
  return (
    <Dialog open onOpenChange={(open) => !open && onClose()}>
      <DialogContent className="max-h-[85vh] overflow-y-auto sm:max-w-2xl" data-testid="page-editor">
        <DialogHeader>
          <DialogTitle>{EDITOR_TITLE}</DialogTitle>
          <DialogDescription>{EDITOR_HINT}</DialogDescription>
        </DialogHeader>
        <ul className="space-y-2">
          {outline(draft).map((row) => (
            <EditorRow key={row.component.id} row={row} types={types} apply={apply} onRemove={remove} />
          ))}
        </ul>
        <AddComponent draft={draft} types={types} apply={apply} />
        <label className="block space-y-1 text-xs font-medium text-foreground">
          {NOTE_LABEL}
          <Input value={note} maxLength={NOTE_MAX_LENGTH} onChange={(event) => setNote(event.target.value)} />
        </label>
        {answer.needs_approval && <p className="text-sm text-muted-foreground" data-testid="page-editor-approval">{NEEDS_APPROVAL_NOTICE}</p>}
        {emptyText && <p className="text-sm text-muted-foreground" data-testid="page-editor-empty-text">{EMPTY_TEXT_SENTENCE}</p>}
        {problem && <p role="alert" className="text-sm text-destructive" data-testid="page-editor-problem">{problem}</p>}
        <DialogFooter>
          <Button variant="outline" onClick={onClose} disabled={save.isLoading}>{CANCEL}</Button>
          <Button onClick={submit} disabled={save.isLoading || unchanged || emptyText}>{SAVE_VERSION}</Button>
        </DialogFooter>
      </DialogContent>
    </Dialog>
  )
}
