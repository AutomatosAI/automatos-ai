'use client'

/**
 * PRD-288 Wave 3 (§11.3, D39) on the PRD-293 anatomy — a module that keeps records, in the side column of the
 * opened module: "Export records" (a workspace manager) in a side card with its result, and "Delete records…"
 * (the workspace's OWNER only) as the dangerous action at the foot, which waits until an export finished in this
 * visit or the server says one was taken, and asks with a box to tick. The server enforces every rule; its
 * refusal sentence is shown in the confirm as it is.
 */
import { useState } from 'react'

import { OUTLINE_BUTTON } from '@/components/settings/parts/chips'
import { DangerAction } from '@/components/settings/parts/danger-action'
import type { ConfirmWords } from '@/components/settings/parts/confirm-with-tick'
import { SideCard } from '@/components/settings/parts/section-frame'
import {
  DELETE_CONFIRM, DELETE_RECORDS, DELETE_TITLE, DELETE_WILL, DELETE_WILL_NOT, EXPORTING, EXPORT_FIRST, EXPORT_RECORDS,
  deleteDoneSentence, exportDoneSentence,
} from '@/components/settings/modules/module-data-labels'
import { Button } from '@/components/ui/button'
import { useWorkspace } from '@/components/workspace-provider'
import { useDeleteModuleRecords, useExportModuleRecords } from '@/hooks/use-module-data'
import { useModuleRecordTypes } from '@/hooks/use-module-records'
import type { ModuleRow } from '@/lib/modules/types'
import { themeErrorMessage } from '@/lib/theme-host/api'

import { DELETE_ACTION_LINE, DELETE_TICK, RECORDS_LINE, RECORDS_TITLE, deleteChange } from './copy'

const OWNER_ROLE = 'owner'

/** The server's sentence for a refused delete, on the error the confirm shows (keeping its status). */
function refusalOf(error: unknown): Error {
  const status = (error as { status?: unknown } | null)?.status
  return Object.assign(new Error(themeErrorMessage(error)), { status })
}

function confirmWords(name: string): ConfirmWords {
  return {
    title: DELETE_TITLE, intro: DELETE_WILL, changes: [deleteChange(name)], note: DELETE_WILL_NOT,
    tickLabel: DELETE_TICK, confirmLabel: DELETE_CONFIRM,
  }
}

export function ModuleRecords({ row }: { readonly row: ModuleRow }) {
  const isOwner = useWorkspace().workspace?.role === OWNER_ROLE
  const types = useModuleRecordTypes(row.id)
  const exporter = useExportModuleRecords(row.id)
  const remove = useDeleteModuleRecords(row.id)
  const [exportedHere, setExportedHere] = useState(false)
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
  const runDelete = async () => {
    const done = await remove.mutateAsync().catch((error: unknown) => { throw refusalOf(error) })
    setExportedHere(false)
    setResult(deleteDoneSentence(done.deleted, done.kept))
  }

  return (
    <>
      <SideCard title={RECORDS_TITLE} testId="module-data">
        <p className="m-0 text-[13px] leading-normal text-muted-foreground">{RECORDS_LINE}</p>
        <div className="flex">
          <Button type="button" variant="outline" className={OUTLINE_BUTTON} onClick={() => { void runExport() }} disabled={exporter.isLoading}>
            {exporter.isLoading ? EXPORTING : EXPORT_RECORDS}
          </Button>
        </div>
        {result && <p className="m-0 text-[12.5px] text-foreground" data-testid="module-data-result">{result}</p>}
      </SideCard>
      {isOwner && (
        <DangerAction
          title={DELETE_RECORDS} actionLabel={DELETE_RECORDS} testId="module-delete-records"
          description={exported ? DELETE_ACTION_LINE : `${DELETE_ACTION_LINE} ${EXPORT_FIRST}`}
          confirm={confirmWords(row.name)} onConfirm={runDelete} disabled={!exported}
        />
      )}
    </>
  )
}
