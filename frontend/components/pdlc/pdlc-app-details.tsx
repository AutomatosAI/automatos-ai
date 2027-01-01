'use client'

import { useEffect, useRef, useState } from 'react'

import { ErrorNote, LoadFailedNote, StatusBadge, type StatusVariant } from '@/components/shared'
import { Button } from '@/components/ui/button'
import { Input } from '@/components/ui/input'
import type { PdlcApp, PdlcAppLevel, PdlcBranchProtection } from '@/lib/api/pdlc'
import type { ErrorText } from '@/lib/error-text'
import type { FirstCheck } from './front/use-first-check'
import { PdlcAppEditor } from './pdlc-app-editor'
import { PdlcAppLevelControls } from './pdlc-app-level-controls'

const LEVEL_BADGE: Record<PdlcAppLevel, { label: string; status: StatusVariant }> = {
  connected: { label: 'Connected', status: 'neutral' },
  checkable: { label: 'Checkable', status: 'info' },
  traceable: { label: 'Traceable', status: 'info' },
  releasable: { label: 'Releasable', status: 'success' },
}

const SHA_LENGTH = 40

function AppBadges({ app, protection }: { readonly app: PdlcApp; readonly protection: PdlcBranchProtection | null }) {
  const level = LEVEL_BADGE[app.level] ?? { label: app.level ?? 'Level unknown', status: 'neutral' }
  return (
    <div className="space-y-1">
      <div className="flex flex-wrap items-center gap-2">
        <StatusBadge status={level.status}>{level.label}</StatusBadge>
        {protection && (
          <StatusBadge status={protection.protected ? 'success' : 'warning'}>
            {protection.protected ? 'Protected' : 'Not protected'}
          </StatusBadge>
        )}
        {app.container_build_enabled && <StatusBadge status="info">Container build</StatusBadge>}
        {app.merge_enabled && <StatusBadge status="primary">Merge enabled</StatusBadge>}
      </div>
      <p className="break-words font-mono text-xs text-muted-foreground">
        {app.repository} · folder {app.folder} · branch {app.default_branch}
      </p>
    </div>
  )
}

function ProtectionNote({ protection }: { readonly protection: PdlcBranchProtection }) {
  const missing = protection.missing_reasons ?? []
  if (protection.protected || missing.length === 0) return null
  return (
    <div role="note" className="space-y-1 rounded-lg border border-warning/40 bg-warning/10 p-3 text-xs">
      <p className="font-medium text-foreground">Branch protection is incomplete ({protection.expected_check_name}):</p>
      <ul className="list-disc space-y-0.5 pl-4 text-muted-foreground">
        {missing.map((reason) => <li key={reason}>{reason}</li>)}
      </ul>
    </div>
  )
}

/** The check of the app's own main version, at a commit an engineer names, or at the latest one. */
function MainBaseline({ app, check, canAct }: { readonly app: PdlcApp; readonly check: FirstCheck; readonly canAct: boolean }) {
  const [commit, setCommit] = useState('')
  const [invalid, setInvalid] = useState(false)
  const baseline = app.main_baseline
  const run = () => {
    const clean = commit.trim()
    const wrong = clean !== '' && clean.length !== SHA_LENGTH
    setInvalid(wrong)
    if (!wrong) void check.start(clean ? { commit: clean } : {})
  }
  return (
    <div className="space-y-2 border-t border-border pt-3 text-xs">
      <p className="text-muted-foreground">
        {baseline ? (
          <>
            Main baseline: <strong className="text-foreground">{baseline.outcome ?? 'outcome not recorded'}</strong>
            {' · '}{baseline.counted && baseline.tests_run != null ? `${baseline.tests_run} tests` : 'uncounted'}
            {baseline.commit && <>{' · '}<span className="font-mono">{baseline.commit.slice(0, 8)}</span></>}
          </>
        ) : 'No main baseline recorded yet.'}
      </p>
      {canAct && (
        <div className="flex flex-wrap items-center gap-2">
          <Input
            aria-label={`Baseline commit SHA for ${app.name}`}
            className="h-9 min-w-0 flex-[1_1_220px] font-mono text-xs"
            placeholder={`40-char commit SHA on ${app.default_branch}, or empty for the latest`}
            value={commit}
            onChange={(event) => setCommit(event.target.value)}
            disabled={check.running}
          />
          <Button size="sm" variant="outline" disabled={check.running} onClick={run}>
            {check.running ? 'Running...' : 'Run main baseline'}
          </Button>
        </div>
      )}
      <ErrorNote error={invalid ? 'Enter a full 40-character commit SHA from the protected branch.' : null} />
    </div>
  )
}

export interface PdlcAppDetailsProps {
  readonly app: PdlcApp
  readonly protection: PdlcBranchProtection | null
  readonly protectionError: ErrorText | null
  readonly protectionLoading: boolean
  readonly onRetryProtection: () => void
  readonly check: FirstCheck
  readonly canAct: boolean
  readonly canManage: boolean
  readonly editing: boolean
  /** The form was opened to say how the app is tested: the keyboard goes to that field. */
  readonly atTests?: boolean
  readonly onEditing: (editing: boolean) => void
  /** How often a check that runs here is asked about. */
  readonly pollMs?: number
  /** Something about the app changed: read it again. */
  readonly onChanged: () => void
}

/** What an engineer sees of an app: its level, its branch's protection, the main baseline, and every field. */
export function PdlcAppDetails(props: PdlcAppDetailsProps) {
  const { app, protection, canAct, canManage, editing, atTests = false, onEditing, onChanged } = props
  const form = useRef<HTMLDivElement>(null)
  // The form can be asked for from the top of the page, where it isn't seen: the page and the keyboard go to it.
  useEffect(() => {
    if (!editing) return
    const field = form.current?.querySelector<HTMLElement>(atTests ? '#pdlc-app-check' : '#pdlc-app-name')
    const top = atTests ? field : form.current
    top?.scrollIntoView?.({ block: atTests ? 'center' : 'start' })
    field?.focus({ preventScroll: true })
  }, [editing, atTests])
  return (
    <div className="space-y-3">
      <div className="flex flex-wrap items-start justify-between gap-2">
        <AppBadges app={app} protection={protection} />
        {canAct && !editing && <Button size="sm" variant="outline" onClick={() => onEditing(true)}>Edit</Button>}
      </div>
      {protection && <ProtectionNote protection={protection} />}
      <LoadFailedNote error={props.protectionError} loading={props.protectionLoading} onRetry={props.onRetryProtection} />
      <MainBaseline app={app} check={props.check} canAct={canAct} />
      <PdlcAppLevelControls app={app} canManage={canManage} pollMs={props.pollMs} onVerified={onChanged} />
      {editing && canAct && (
        <div ref={form}>
          <PdlcAppEditor
            existing={app}
            canManage={canManage}
            onCancel={() => onEditing(false)}
            onSaved={() => {
              onEditing(false)
              onChanged()
            }}
          />
        </div>
      )}
    </div>
  )
}
