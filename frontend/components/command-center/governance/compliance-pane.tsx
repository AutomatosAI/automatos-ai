'use client'

/**
 * CompliancePane — PRD-196 S7 (P2-15, governance I.4). GDPR self-service the
 * API already guards: export the bundle, erase a data subject (rendering the
 * honest gaps + untagged-history report — the point, not a footnote), which asks
 * first (PRD-315 8.5), and erase the whole workspace behind the typed confirmation
 * the API enforces.
 */

import { useEffect, useState } from 'react'
import { Download, ShieldOff, AlertTriangle, Loader2 } from 'lucide-react'
import { DeleteConfirmation } from '@/components/shared/delete-confirmation'
import { Button } from '@/components/ui/button'
import { Alert, AlertDescription } from '@/components/ui/alert'
import { toast } from 'sonner'
import { apiClient } from '@/lib/api-client'
import { useGdprEraseSubject, useGdprEraseWorkspace } from '@/hooks/use-gdpr'
import type { GdprSubjectErasureResult } from '@/lib/api-client'
import { LegalHolds } from './legal-holds'

/** Says the export was downloaded, or which parts are missing from it. */
function sayExported(bundle: { complete?: boolean; failed?: string[] }) {
  if (bundle.complete === false) {
    toast.warning(`Export downloaded, but it is not complete. Could not be read: ${(bundle.failed ?? []).join(', ')}`)
  } else {
    toast.success('Export downloaded')
  }
}

export function CompliancePane() {
  const [exporting, setExporting] = useState(false)
  const [subjectId, setSubjectId] = useState('')
  const [askingSubject, setAskingSubject] = useState(false)
  const [confirmWs, setConfirmWs] = useState('')
  const [currentWs, setCurrentWs] = useState<string | null>(null)

  const eraseSubject = useGdprEraseSubject()
  const eraseWorkspace = useGdprEraseWorkspace()

  useEffect(() => {
    if (typeof window !== 'undefined') {
      setCurrentWs(
        localStorage.getItem('last_active_workspace') || localStorage.getItem('last_active_org'),
      )
    }
  }, [])

  const handleExport = async () => {
    setExporting(true)
    try {
      const bundle = await apiClient.getGdprExport()
      const blob = new Blob([JSON.stringify(bundle, null, 2)], { type: 'application/json' })
      const url = URL.createObjectURL(blob)
      const a = document.createElement('a')
      a.href = url
      a.download = `gdpr-export-${new Date().toISOString().slice(0, 10)}.json`
      a.click()
      URL.revokeObjectURL(url)
      sayExported(bundle)
    } catch {
      toast.error('Export failed — workspace admin only')
    } finally {
      setExporting(false)
    }
  }

  const handleEraseSubject = async () => {
    const sid = subjectId.trim()
    if (!sid) return
    try {
      const { held } = await eraseSubject.mutateAsync(sid)
      if (held) toast.warning('Nothing was erased: a legal hold keeps them')
      else toast.success('Subject erase ran — see the report below')
    } catch (error) {
      toast.error('Subject erase failed')
      throw error  // the question stays open, so the admin can try again
    }
  }

  const handleEraseWorkspace = async () => {
    try {
      const { held } = await eraseWorkspace.mutateAsync(confirmWs.trim())
      toast.success(held ? 'The workspace is closed. A legal hold keeps its data until it is lifted' : 'Workspace erased')
    } catch {
      toast.error('Workspace erase failed')
    }
  }

  const result = eraseSubject.data
  const canEraseWorkspace = confirmWs.trim() !== '' && confirmWs.trim() === (currentWs ?? '')

  return (
    <div className="flex flex-col gap-6">
      {/* Export */}
      <section className="flex flex-col gap-2">
        <h3 className="text-xs font-semibold uppercase tracking-wide text-muted-foreground">
          Export
        </h3>
        <p className="text-xs text-muted-foreground">
          Download a portable JSON bundle of this workspace’s data (SQL + field + durable memory).
        </p>
        <div>
          <Button size="sm" variant="outline" disabled={exporting} onClick={handleExport}>
            {exporting ? <Loader2 className="h-4 w-4 mr-1 animate-spin" /> : <Download className="h-4 w-4 mr-1" />}
            Export data
          </Button>
        </div>
      </section>

      {/* Erase subject */}
      <section className="flex flex-col gap-2">
        <h3 className="text-xs font-semibold uppercase tracking-wide text-muted-foreground">
          Erase a data subject
        </h3>
        <p className="text-xs text-muted-foreground">
          Filter-deletes a subject’s tagged field + durable memories. The report shows exactly what
          was and was <strong>not</strong> deleted — a defensible answer includes the gaps.
        </p>
        <div className="flex gap-2">
          <input
            type="text"
            aria-label="Subject id"
            value={subjectId}
            onChange={(e) => setSubjectId(e.target.value)}
            placeholder="user:123"
            className="flex-1 rounded border border-border bg-background px-2 py-1 text-sm"
          />
          <Button size="sm" disabled={!subjectId.trim() || eraseSubject.isLoading} onClick={() => setAskingSubject(true)}>
            {eraseSubject.isLoading ? 'Erasing…' : 'Erase subject'}
          </Button>
        </div>

        <DeleteConfirmation
          open={askingSubject}
          onOpenChange={setAskingSubject}
          title={`Erase ${subjectId.trim()}?`}
          description="The memories tagged with this id are deleted for good. This cannot be undone. The report then shows what was and was not deleted."
          confirmLabel="Erase subject"
          onConfirm={handleEraseSubject}
        />

        {result && (result.held ? <Held result={result} /> : <EraseReport result={result} />)}
      </section>

      <LegalHolds />

      {/* Erase workspace */}
      <section className="flex flex-col gap-2">
        <h3 className="text-xs font-semibold uppercase tracking-wide text-muted-foreground">
          Erase this workspace
        </h3>
        <Alert variant="destructive" size="compact" role="note" className="bg-destructive/10">
          <ShieldOff />
          <AlertDescription className="text-xs text-foreground">
            Irreversible. Deletes every store for this workspace. Type the workspace id
            {currentWs ? <> (<code className="font-mono text-destructive">{currentWs}</code>)</> : ''} to confirm.
          </AlertDescription>
        </Alert>
        <div className="flex gap-2">
          <input
            type="text"
            aria-label="Confirm workspace id"
            value={confirmWs}
            onChange={(e) => setConfirmWs(e.target.value)}
            placeholder="workspace id"
            className="flex-1 rounded border border-border bg-background px-2 py-1 text-sm"
          />
          <Button
            size="sm"
            variant="destructive"
            disabled={!canEraseWorkspace || eraseWorkspace.isLoading}
            onClick={handleEraseWorkspace}
          >
            {eraseWorkspace.isLoading ? 'Erasing…' : 'Erase workspace'}
          </Button>
        </div>
      </section>
    </div>
  )
}

/** Nothing was erased yet, and what to tell the person who asked. */
function Held({ result }: { result: GdprSubjectErasureResult }) {
  return (
    <Alert variant="warning" size="compact" role="note">
      <AlertTriangle />
      <AlertDescription className="text-xs">
        <p className="font-medium">Nothing was erased for {result.subject_id}: a legal hold keeps their data</p>
        <p className="mt-0.5 text-muted-foreground">
          It is erased once the hold is lifted. Tell them so within a month of their request.
          {result.reference && <> Reference <code className="break-all font-mono">{result.reference}</code></>}
        </p>
      </AlertDescription>
    </Alert>
  )
}

/** What an erase did and did not delete: the gaps are the point, not a footnote. */
function EraseReport({ result }: { result: GdprSubjectErasureResult }) {
  return (
    <div className="mt-1 flex flex-col gap-2 rounded border border-border bg-background/50 p-3 text-xs">
      <p className="font-medium">Erase report for {result.subject_id}</p>
      <ul className="text-muted-foreground">
        <li>Field memory deleted: <span className="text-foreground">{result.derived.field_memory_deleted}</span></li>
        <li>Durable memory deleted: <span className="text-foreground">{result.derived.durable_memory_deleted}</span></li>
        <li>SQL deleted: <span className="text-foreground">{result.sql?.deleted ?? 0}</span></li>
      </ul>

      {result.gaps?.length > 0 && (
        <Alert variant="warning" size="compact" role="note">
          <AlertTriangle />
          <AlertDescription className="text-xs">
            <p className="font-medium">Could not delete (documented gaps)</p>
            {result.gaps.map((g) => (
              <p key={g.store} className="mt-0.5 text-muted-foreground">
                <strong className="text-foreground">{g.store}</strong>: {g.reason}
              </p>
            ))}
          </AlertDescription>
        </Alert>
      )}

      {result.untagged_history && (
        <div className="rounded border border-border px-2 py-1.5">
          <p className="font-medium">Untagged history ({result.untagged_history.stores.join(', ')})</p>
          <p className="mt-0.5 text-muted-foreground">{result.untagged_history.reason}</p>
        </div>
      )}
    </div>
  )
}
