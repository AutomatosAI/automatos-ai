'use client'

/**
 * PRD-326 Wave 2A (US-202, US-203) — PDLC Automation Blueprints Panel.
 * Displays app/workspace automation blueprints, staging confirmation preview (`POST .../stage`),
 * and unified production approval (`POST .../approve-prod`). Uses semantic dark-mode tokens only.
 */
import { useCallback, useEffect, useRef, useState } from 'react'
import { Workflow } from 'lucide-react'

import {
  getPdlcBlueprint,
  listPdlcBlueprints,
  type BlueprintApprovalCardPayload,
  type PdlcBlueprintRecord,
} from '@/lib/api/pdlc-blueprints'
import { ErrorNote, type ErrorNoteText } from '@/components/shared'
import { errorText } from '@/lib/error-text'
import { PdlcBlueprintRow } from './pdlc-blueprint-row'
import { LoadFailedNote } from './pdlc-load-failed-note'

const LOAD_FAILED = 'Could not load the automation blueprints.'

export interface PdlcBlueprintPanelProps {
  readonly appId?: string
  readonly appName?: string
  readonly canManage: boolean
  readonly initialBlueprints?: readonly PdlcBlueprintRecord[]
}

export function PdlcBlueprintPanel({
  appId,
  appName,
  canManage,
  initialBlueprints,
}: PdlcBlueprintPanelProps) {
  const [items, setItems] = useState<readonly PdlcBlueprintRecord[]>(initialBlueprints ?? [])
  const [loading, setLoading] = useState(initialBlueprints === undefined)
  const [stagingId, setStagingId] = useState<string | null>(null)
  const [approvalCards, setApprovalCards] = useState<Record<string, BlueprintApprovalCardPayload>>({})
  const [expandedApprovalId, setExpandedApprovalId] = useState<string | null>(null)
  const [statusMsg, setStatusMsg] = useState<string | null>(null)
  const [errorMsg, setErrorMsg] = useState<ErrorNoteText | null>(null)
  const [loadError, setLoadError] = useState<ErrorNoteText | null>(null)
  const reqGenRef = useRef(0)

  const load = useCallback(async () => {
    const gen = ++reqGenRef.current
    setLoading(true)
    try {
      const res = await listPdlcBlueprints(appId)
      if (gen !== reqGenRef.current) return
      const loaded = Array.isArray(res?.blueprints)
      if (loaded) setItems(res.blueprints)
      setLoadError(loaded ? null : errorText(null, LOAD_FAILED))
    } catch (err) {
      if (gen === reqGenRef.current) setLoadError(errorText(err, LOAD_FAILED))
    } finally {
      if (gen === reqGenRef.current) setLoading(false)
    }
  }, [appId])

  useEffect(() => {
    if (initialBlueprints === undefined) void load()
  }, [initialBlueprints, load])

  const openApproval = async (bp: PdlcBlueprintRecord) => {
    setErrorMsg(null)
    if (expandedApprovalId === bp.id) {
      setExpandedApprovalId(null)
      return
    }
    const cached = approvalCards[bp.id] ?? bp.approval_card
    if (cached) {
      setApprovalCards((prev) => ({ ...prev, [bp.id]: cached }))
      setExpandedApprovalId(bp.id)
      return
    }
    try {
      const detail = await getPdlcBlueprint(bp.id)
      setApprovalCards((prev) => ({ ...prev, [bp.id]: detail.approval_card }))
      setExpandedApprovalId(bp.id)
    } catch (err) {
      setErrorMsg(errorText(err, 'Could not load blueprint approval card.'))
    }
  }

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
      <ErrorNote error={errorMsg} />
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
              canManage={canManage}
              isStaging={stagingId === bp.id}
              isApprovalOpen={expandedApprovalId === bp.id}
              approvalCard={approvalCards[bp.id] ?? bp.approval_card ?? null}
              onToggleStage={() => setStagingId((cur) => (cur === bp.id ? null : bp.id))}
              onToggleApproval={() => void openApproval(bp)}
              onStaged={(res) => {
                setStagingId(null)
                setItems((prev) => prev.map((it) => (it.id === bp.id ? res.blueprint : it)))
                setApprovalCards((prev) => ({ ...prev, [bp.id]: res.approval_card }))
                setExpandedApprovalId(bp.id)
                setStatusMsg(`Staged companion workflow ${res.stg_workflow_id} for ${bp.trigger_event}.`)
              }}
              onApproved={(res) => {
                setItems((prev) => prev.map((it) => (it.id === bp.id ? res.blueprint : it)))
                setStatusMsg(`Approved production workflow ${res.prod_workflow_id} (Grant #${res.approval_grant_id}).`)
              }}
            />
          ))}
        </div>
      )}
    </section>
  )
}
