'use client'

/**
 * PRD-326 Wave 2A (US-202, US-203) — PDLC Automation Blueprints Panel.
 * Displays app/workspace automation blueprints, staging confirmation preview (`POST .../stage`),
 * and unified production approval (`POST .../approve-prod`). Uses semantic dark-mode tokens only.
 */
import { useCallback, useEffect, useRef, useState } from 'react'
import { Workflow } from 'lucide-react'

import {
  listPdlcBlueprints,
  type BlueprintApprovalCardPayload,
  type ListBlueprintsResponse,
  type PdlcBlueprintRecord,
} from '@/lib/api/pdlc-blueprints'
import { isSettled } from '@/components/chatbot/blueprint-approval-words'
import { type ErrorNoteText, LoadFailedNote } from '@/components/shared'
import { errorText } from '@/lib/error-text'
import { PdlcBlueprintRow } from './pdlc-blueprint-row'


export interface PdlcBlueprintPanelProps {
  readonly appId?: string
  readonly appName?: string
  readonly canManage: boolean
  readonly initialBlueprints?: readonly PdlcBlueprintRecord[]
}

const ASK_TO_APPROVE = 'Only an owner or admin of this workspace can approve this automation.'

export function PdlcBlueprintPanel({
  appId,
  appName,
  canManage,
  initialBlueprints,
}: PdlcBlueprintPanelProps) {
  const [items, setItems] = useState<readonly PdlcBlueprintRecord[]>(initialBlueprints ?? [])
  const [viewer, setViewer] = useState<ListBlueprintsResponse['viewer']>(undefined)
  const [loading, setLoading] = useState(initialBlueprints === undefined)
  const [stagingId, setStagingId] = useState<string | null>(null)
  const [approvalCards, setApprovalCards] = useState<Record<string, BlueprintApprovalCardPayload>>({})
  const [expandedApprovalId, setExpandedApprovalId] = useState<string | null>(null)
  const [statusMsg, setStatusMsg] = useState<string | null>(null)
  const [loadError, setLoadError] = useState<ErrorNoteText | null>(null)
  const reqGenRef = useRef(0)

  const load = useCallback(async () => {
    const gen = ++reqGenRef.current
    setLoading(true)
    const failed = `Could not load the automation blueprints${appName ? ` for ${appName}` : ''}.`
    try {
      const res = await listPdlcBlueprints(appId)
      if (gen !== reqGenRef.current) return
      const loaded = Array.isArray(res?.blueprints)
      if (loaded) {
        setItems(res.blueprints)
        setViewer(res.viewer)
      }
      setLoadError(loaded ? null : errorText(null, failed))
    } catch (err) {
      if (gen === reqGenRef.current) setLoadError(errorText(err, failed))
    } finally {
      if (gen === reqGenRef.current) setLoading(false)
    }
  }, [appId, appName])

  useEffect(() => {
    if (initialBlueprints === undefined) void load()
  }, [initialBlueprints, load])

  // The server says who may approve. Without its word, whoever manages the apps may.
  const mayApprove = viewer?.may_approve ?? canManage

  return (
    <section
      id={appId ? `blueprints-${appId}` : undefined}
      aria-label={appName ? `Automation blueprints for ${appName}` : 'Automation blueprints'}
      data-testid={appId ? `pdlc-blueprint-panel-${appId}` : 'pdlc-blueprint-panel'}
      className="scroll-mt-6 border-t border-border pt-3 space-y-3"
    >
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-2">
          <Workflow className="h-4 w-4 text-primary" aria-hidden="true" />
          <h4 className="text-xs font-semibold text-foreground">Automation Blueprints</h4>
        </div>
        {!loadError && <span className="text-xs text-muted-foreground">{items.length} configured</span>}
      </div>
      {statusMsg && <p role="status" className="text-xs text-muted-foreground">{statusMsg}</p>}
      <LoadFailedNote error={loadError} loading={loading} onRetry={() => void load()} />
      {loading && items.length === 0 ? (
        <p className="text-xs text-muted-foreground">Loading automation blueprints…</p>
      ) : loadError && items.length === 0 ? null : items.length === 0 ? (
        <p className="text-xs text-muted-foreground">No automation blueprints composed yet.</p>
      ) : (
        <div className="space-y-2.5">
          {items.map((bp) => (
            <PdlcBlueprintRow
              key={bp.id}
              blueprint={bp}
              canManage={mayApprove}
              isStaging={stagingId === bp.id}
              isApprovalOpen={expandedApprovalId === bp.id}
              approvalCard={approvalCards[bp.id] ?? bp.approval_card ?? null}
              onToggleStage={() => setStagingId((cur) => (cur === bp.id ? null : bp.id))}
              onToggleApproval={() => setExpandedApprovalId((cur) => (cur === bp.id ? null : bp.id))}
              onStaged={(res) => {
                setStagingId(null)
                setItems((prev) => prev.map((it) => (it.id === bp.id ? res.blueprint : it)))
                setApprovalCards((prev) => ({ ...prev, [bp.id]: res.approval_card }))
                setExpandedApprovalId(bp.id)
                setStatusMsg(`Staged companion workflow ${res.stg_workflow_id} for ${bp.trigger_event}.`)
              }}
              onApproved={(res) => {
                setItems((prev) => prev.map((it) => (it.id === bp.id ? res.blueprint : it)))
                setApprovalCards((prev) => ({ ...prev, [bp.id]: res.approval_card }))
                setStatusMsg(null) // the card itself says what was done
              }}
            />
          ))}
        </div>
      )}
      {!mayApprove && items.some((bp) => !isSettled(bp.status)) && (
        <p data-testid="who-can-approve" className="text-xs text-muted-foreground">{viewer?.reason ?? ASK_TO_APPROVE}</p>
      )}
    </section>
  )
}
