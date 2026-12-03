'use client'

/**
 * PRD-288 Wave 3 (§11.3, D39) — a module that keeps records gets two actions in its row: "Export
 * records" (a workspace manager) and "Delete records…" (the workspace's OWNER only, after an
 * export finished in this visit or the server says one was taken). The server enforces every rule;
 * its refusal sentence is shown as it is.
 */
import { useState } from 'react'

import { Button } from '@/components/ui/button'
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle,
} from '@/components/ui/dialog'
import { useWorkspace } from '@/components/workspace-provider'
import { useDeleteModuleRecords, useExportModuleRecords } from '@/hooks/use-module-data'
import { useModuleRecordTypes } from '@/hooks/use-module-records'
import { themeErrorMessage } from '@/lib/theme-host/api'
import type { ModuleRow } from '@/lib/modules/types'

import {
  CANCEL,
  DELETE_CONFIRM,
  DELETE_RECORDS,
  DELETE_TITLE,
  DELETE_WILL,
  DELETE_WILL_NOT,
  EXPORTING,
  EXPORT_FIRST,
  EXPORT_RECORDS,
  deleteDoneSentence,
  exportDoneSentence,
} from './module-data-labels'

const RECORDS_SOCKET = 'records'
const OWNER_ROLE = 'owner'

/** True when the module has a part with the `records` socket. */
export function keepsRecords(row: ModuleRow): boolean {
  return row.parts.some((part) => part.socket === RECORDS_SOCKET)
}

function DeleteDialog({ row, open, onClose, onDone }: {
  readonly row: ModuleRow
  readonly open: boolean
  readonly onClose: () => void
  readonly onDone: (sentence: string) => void
}) {
  const remove = useDeleteModuleRecords(row.id)
  const confirm = async () => {
    try {
      const result = await remove.mutateAsync()
      onDone(deleteDoneSentence(result.deleted, result.kept))
      onClose()
    } catch {
      // the refusal stays on `remove.error`, shown below as the server wrote it
    }
  }
  return (
    <Dialog open={open} onOpenChange={(next) => !next && onClose()}>
      <DialogContent className="sm:max-w-md" data-testid="module-delete-records-dialog">
        <DialogHeader>
          <DialogTitle>{DELETE_TITLE}</DialogTitle>
          <DialogDescription>{DELETE_WILL}</DialogDescription>
        </DialogHeader>
        <p className="text-sm text-muted-foreground">{DELETE_WILL_NOT}</p>
        {remove.isError && (
          <p role="alert" className="text-sm text-destructive" data-testid="module-delete-refusal">
            {themeErrorMessage(remove.error)}
          </p>
        )}
        <DialogFooter>
          <Button variant="outline" onClick={onClose} disabled={remove.isLoading}>{CANCEL}</Button>
          <Button variant="destructive" onClick={confirm} disabled={remove.isLoading}>{DELETE_CONFIRM}</Button>
        </DialogFooter>
      </DialogContent>
    </Dialog>
  )
}

export function ModuleData({ row }: { readonly row: ModuleRow }) {
  const role = useWorkspace().workspace?.role
  const types = useModuleRecordTypes(row.id)
  const exporter = useExportModuleRecords(row.id)
  const [exportedHere, setExportedHere] = useState(false)
  const [asking, setAsking] = useState(false)
  const [result, setResult] = useState<string | null>(null)
  const exported = exportedHere || !!types.data?.exported_at

  const runExport = async () => {
    setResult(null)
    try {
      const done = await exporter.mutateAsync()
      setExportedHere(true)
      setResult(exportDoneSentence(done.count, done.fileName))
    } catch {
      // the hook told the person why nothing was downloaded
    }
  }

  return (
    <div className="space-y-2" data-testid="module-data">
      <div className="flex flex-wrap gap-2">
        <Button size="sm" variant="outline" onClick={runExport} disabled={exporter.isLoading}>
          {exporter.isLoading ? EXPORTING : EXPORT_RECORDS}
        </Button>
        {role === OWNER_ROLE && (
          <Button size="sm" variant="outline" disabled={!exported} onClick={() => setAsking(true)}>
            {DELETE_RECORDS}
          </Button>
        )}
      </div>
      {role === OWNER_ROLE && !exported && <p className="text-xs text-muted-foreground">{EXPORT_FIRST}</p>}
      {result && <p className="text-xs text-muted-foreground" data-testid="module-data-result">{result}</p>}
      {role === OWNER_ROLE && (
        <DeleteDialog row={row} open={asking} onClose={() => setAsking(false)}
          onDone={(sentence) => { setExportedHere(false); setResult(sentence) }} />
      )}
    </div>
  )
}
