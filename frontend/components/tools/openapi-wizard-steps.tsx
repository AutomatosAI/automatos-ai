'use client'

/**
 * PRD-318 US-304.3 & US-304.4 (D13) — 4-step OpenAPI connector wizard so an admin can add an API
 * from an OpenAPI JSON or YAML file without editing raw JSON:
 *   Step 1: File (upload JSON/YAML OpenAPI 3.x spec, ≤ 2 MiB)
 *   Step 2: What agents may do (tick up to 20 operations; each shows "only reads" or "changes things")
 *   Step 3: Sign-in (choose workspace credential; syncs pack auth_driver to the credential's driver)
 *   Step 4: Agents (choose which agents may use the connector, then Save & Install)
 */
import { useEffect, useRef, useState, type ChangeEvent } from 'react'
import { Upload } from 'lucide-react'

import { apiClient } from '@/lib/api-client'
import type { ConnectorConnectionView } from './connector-types'
import { McpAgentsField } from './mcp-agents-field'
import { parseAgentIdsInput, type McpWorkspaceAgent } from './mcp-connector-types'

export const MAX_OPENAPI_BYTES = 2 * 1024 * 1024

export interface OpenApiOperationItem {
  readonly id: string
  readonly name: string
  readonly method: string
  readonly path: string
  readonly description: string
  readonly risk: string
  readonly read_only: boolean
  readonly requires_confirmation: boolean
  readonly selected: boolean
}

export interface OpenApiImportResponse {
  readonly pack_name: string
  readonly title: string
  readonly version: string
  readonly auth_driver: string
  readonly total_operations: number
  readonly limit: number
  readonly exceeds_limit: boolean
  readonly operations: readonly OpenApiOperationItem[]
  readonly pack: Record<string, unknown>
}

export interface OpenApiWizardProps {
  readonly connections: readonly ConnectorConnectionView[]
  readonly agents: readonly McpWorkspaceAgent[]
  readonly selectedCredId: string
  readonly agentIdsInput: string
  readonly busy: boolean
  readonly onSelectedCredChange: (value: string) => void
  readonly onAgentIdsChange: (value: string) => void
  readonly onPackReady: (packJson: string) => void
  readonly onInstall: () => void
  readonly onCancel: () => void
}

const STEP_LABELS = ['1. File', '2. What agents may do', '3. Sign-in', '4. Agents'] as const

function StepBar({ step }: { readonly step: number }) {
  return (
    <ol className="m-0 flex flex-wrap gap-1.5 list-none p-0 text-[11px]" aria-label="Import steps">
      {STEP_LABELS.map((label, idx) => (
        <li
          key={label}
          className={`rounded-full px-2.5 py-0.5 font-medium ${
            idx === step
              ? 'bg-primary text-primary-foreground'
              : idx < step
                ? 'bg-muted text-foreground'
                : 'bg-muted/40 text-muted-foreground'
          }`}
        >
          {label}
        </li>
      ))}
    </ol>
  )
}

function FileUploadStep({
  importing,
  fileName,
  hasPreview,
  onFile,
  onContinue,
  onCancel,
}: {
  readonly importing: boolean
  readonly fileName: string | null
  readonly hasPreview: boolean
  readonly onFile: (event: ChangeEvent<HTMLInputElement>) => void
  readonly onContinue: () => void
  readonly onCancel: () => void
}) {
  return (
    <div className="space-y-2.5" data-testid="openapi-step-file">
      <p className="m-0 text-xs text-muted-foreground">
        Upload an OpenAPI 3.x description (.json, .yaml, or .yml, up to 2 MB). You will choose which operations agents may call next.
      </p>
      <div className="flex flex-wrap items-center gap-2">
        <label className="inline-flex cursor-pointer items-center gap-2 rounded-md border border-dashed border-border bg-background px-3 py-2 text-xs font-medium hover:bg-muted/40">
          <Upload className="h-3.5 w-3.5" aria-hidden="true" />
          <span>{importing ? 'Reading file…' : fileName ? `Loaded ${fileName} — choose another` : 'Upload OpenAPI file'}</span>
          <input
            type="file"
            accept=".json,.yaml,.yml,application/json,application/yaml,text/yaml"
            onChange={onFile}
            disabled={importing}
            className="sr-only"
            aria-label="Upload OpenAPI file"
          />
        </label>
        {hasPreview && (
          <button type="button" disabled={importing} onClick={onContinue} className="rounded-md bg-primary px-3 py-1.5 text-xs font-medium text-primary-foreground disabled:opacity-50">
            Next: What agents may do
          </button>
        )}
        <button type="button" disabled={importing} onClick={onCancel} className="rounded-md border border-border px-2.5 py-1.5 text-xs">
          Cancel
        </button>
      </div>
    </div>
  )
}

function OperationStep({
  preview,
  selectedIds,
  importing,
  onToggle,
  onBack,
  onContinue,
  onCancel,
}: {
  readonly preview: OpenApiImportResponse
  readonly selectedIds: readonly string[]
  readonly importing: boolean
  readonly onToggle: (id: string) => void
  readonly onBack: () => void
  readonly onContinue: () => void
  readonly onCancel: () => void
}) {
  const atCap = selectedIds.length >= preview.limit
  return (
    <div className="space-y-2.5" data-testid="openapi-step-operations">
      <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
        <span className="font-medium text-foreground">
          {preview.title} — {selectedIds.length} of {preview.limit} operations selected
        </span>
        {preview.exceeds_limit && (
          <span className="rounded bg-warning/15 px-2 py-0.5 text-[11px] font-medium text-warning" data-testid="openapi-limit-notice">
            This file has {preview.total_operations} operations (limit {preview.limit}). Tick which ones agents may use.
          </span>
        )}
      </div>
      <ul className="m-0 max-h-56 list-none space-y-1.5 overflow-y-auto rounded-md border border-border/60 p-2">
        {preview.operations.map((op) => {
          const checked = selectedIds.includes(op.id)
          return (
            <li key={op.id}>
              <label className="flex cursor-pointer items-start justify-between gap-2 rounded px-2 py-1 text-xs hover:bg-muted/40">
                <span className="flex items-start gap-2 min-w-0">
                  <input
                    type="checkbox"
                    checked={checked}
                    disabled={importing || (!checked && atCap)}
                    onChange={() => onToggle(op.id)}
                    aria-label={`${op.method} ${op.path}`}
                    className="mt-0.5"
                  />
                  <span className="min-w-0">
                    <span className="font-mono text-[11px] font-medium text-foreground">{op.method} {op.path}</span>
                    <span className="block truncate text-[11px] text-muted-foreground">{op.description}</span>
                  </span>
                </span>
                <span
                  className={`shrink-0 rounded px-1.5 py-0.5 text-[10px] font-medium ${
                    op.read_only ? 'bg-success/15 text-success' : 'bg-warning/15 text-warning'
                  }`}
                >
                  {op.read_only ? 'only reads' : 'changes things'}
                </span>
              </label>
            </li>
          )
        })}
      </ul>
      <div className="flex flex-wrap items-center gap-2">
        <button type="button" disabled={importing} onClick={onBack} className="rounded-md border border-border px-2.5 py-1 text-xs disabled:opacity-50">Back</button>
        <button
          type="button"
          disabled={importing || selectedIds.length === 0}
          onClick={onContinue}
          className="rounded-md bg-primary px-3 py-1 text-xs font-medium text-primary-foreground disabled:opacity-50"
        >
          {importing ? 'Building…' : 'Next: Sign-in'}
        </button>
        <button type="button" disabled={importing} onClick={onCancel} className="rounded-md border border-border px-2.5 py-1 text-xs disabled:opacity-50">Cancel</button>
      </div>
    </div>
  )
}

function SignInStep({
  connections,
  selectedCredId,
  onSelectCred,
  onBack,
  onNext,
  onCancel,
}: {
  readonly connections: readonly ConnectorConnectionView[]
  readonly selectedCredId: string
  readonly onSelectCred: (credId: string) => void
  readonly onBack: () => void
  readonly onNext: () => void
  readonly onCancel: () => void
}) {
  return (
    <div className="space-y-2.5" data-testid="openapi-step-signin">
      {connections.length === 0 ? (
        <p className="m-0 rounded-md border border-border/60 bg-background px-3 py-2 text-xs text-muted-foreground">
          No compatible workspace connections yet. Add a connection above first, then select it here.
        </p>
      ) : (
        <label className="block space-y-1 text-xs">
          <span className="font-medium">Sign-in credential</span>
          <select
            aria-label="Wizard sign-in credential"
            value={selectedCredId}
            onChange={(e) => onSelectCred(e.target.value)}
            className="w-full rounded-md border border-border bg-background px-2 py-1.5 text-xs"
          >
            <option value="">Select a credential…</option>
            {connections.map((c) => (
              <option key={c.id} value={String(c.id)}>{c.name} ({c.driver})</option>
            ))}
          </select>
        </label>
      )}
      <div className="flex flex-wrap items-center gap-2">
        <button type="button" onClick={onBack} className="rounded-md border border-border px-2.5 py-1 text-xs">Back</button>
        <button
          type="button"
          disabled={!selectedCredId}
          onClick={onNext}
          className="rounded-md bg-primary px-3 py-1 text-xs font-medium text-primary-foreground disabled:opacity-50"
        >
          Next: Agents
        </button>
        <button type="button" onClick={onCancel} className="rounded-md border border-border px-2.5 py-1 text-xs">Cancel</button>
      </div>
    </div>
  )
}

function AgentsStep({
  agents,
  agentIdsInput,
  selectedCredId,
  busy,
  onAgentIdsChange,
  onBack,
  onInstall,
  onCancel,
}: {
  readonly agents: readonly McpWorkspaceAgent[]
  readonly agentIdsInput: string
  readonly selectedCredId: string
  readonly busy: boolean
  readonly onAgentIdsChange: (value: string) => void
  readonly onBack: () => void
  readonly onInstall: () => void
  readonly onCancel: () => void
}) {
  const { invalidTokens } = parseAgentIdsInput(agentIdsInput)
  return (
    <div className="space-y-2.5" data-testid="openapi-step-agents">
      <McpAgentsField
        agentsInput={agentIdsInput}
        agents={agents}
        onChange={onAgentIdsChange}
        label="Agents that may use this API"
        help="Each selected agent gets the operations you ticked."
        emptyWarning="No agents listed: no agent can use this API until you add one."
      />
      <div className="flex flex-wrap items-center gap-2">
        <button type="button" disabled={busy} onClick={onBack} className="rounded-md border border-border px-2.5 py-1 text-xs disabled:opacity-50">Back</button>
        <button
          type="button"
          disabled={busy || invalidTokens.length > 0 || !selectedCredId}
          onClick={onInstall}
          className="rounded-md bg-primary px-3 py-1 text-xs font-medium text-primary-foreground disabled:opacity-50"
        >
          {busy ? 'Saving…' : 'Save & Install API'}
        </button>
        <button type="button" disabled={busy} onClick={onCancel} className="rounded-md border border-border px-2.5 py-1 text-xs disabled:opacity-50">Cancel</button>
      </div>
    </div>
  )
}

export function OpenApiImportWizard(props: OpenApiWizardProps) {
  const { connections, agents, selectedCredId, agentIdsInput, busy, onSelectedCredChange, onAgentIdsChange, onPackReady, onInstall, onCancel } = props
  const [step, setStep] = useState(0)
  const [rawContent, setRawContent] = useState('')
  const [fileName, setFileName] = useState<string | null>(null)
  const [preview, setPreview] = useState<OpenApiImportResponse | null>(null)
  const [selectedOps, setSelectedOps] = useState<string[]>([])
  const [importing, setImporting] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const reqIdRef = useRef(0)

  useEffect(() => () => { reqIdRef.current += 1 }, [])

  const currentDriver = connections.find((c) => String(c.id) === selectedCredId)?.driver ?? 'generic_api'

  const runImport = async (content: string, selected?: readonly string[], authDriver = currentDriver) => {
    const reqId = ++reqIdRef.current
    setImporting(true)
    setError(null)
    try {
      const res = await apiClient.post<OpenApiImportResponse>('/api/partner-packs/import-openapi', {
        content,
        auth_driver: authDriver,
        ...(selected ? { selected_operations: [...selected] } : {}),
      })
      if (reqId !== reqIdRef.current) return null
      setPreview(res)
      setSelectedOps(res.operations.filter((o) => o.selected).map((o) => o.id))
      onPackReady(JSON.stringify(res.pack, null, 2))
      return res
    } catch (err) {
      if (reqId === reqIdRef.current) setError(err instanceof Error ? err.message : 'Could not import that OpenAPI file.')
      return null
    } finally {
      if (reqId === reqIdRef.current) setImporting(false)
    }
  }

  const handleFile = async (event: ChangeEvent<HTMLInputElement>) => {
    const input = event.target
    const file = input.files?.[0]
    if (!file) return
    try {
      if (typeof file.size === 'number' && file.size > MAX_OPENAPI_BYTES) {
        setError('OpenAPI file exceeds the 2 MB maximum size.')
        return
      }
      const text = await file.text()
      setFileName(file.name)
      setRawContent(text)
      const res = await runImport(text)
      if (res) setStep(1)
    } catch {
      setError('Could not read that file. Try choosing a JSON or YAML OpenAPI file again.')
    } finally {
      input.value = ''
    }
  }

  const toggleOp = (id: string) => {
    setSelectedOps((prev) => {
      if (prev.includes(id)) return prev.filter((item) => item !== id)
      if (preview && prev.length >= preview.limit) return prev
      return [...prev, id]
    })
  }

  const handleSelectCred = (credId: string) => {
    onSelectedCredChange(credId)
    const chosen = connections.find((c) => String(c.id) === credId)
    if (preview && chosen?.driver) {
      const aligned = { ...preview.pack, auth_driver: chosen.driver }
      setPreview({ ...preview, auth_driver: chosen.driver, pack: aligned })
      onPackReady(JSON.stringify(aligned, null, 2))
    }
  }

  const handleConfirmOps = async () => {
    const res = await runImport(rawContent, selectedOps)
    if (res) setStep(2)
  }

  const goBackTo = (target: number) => { reqIdRef.current += 1; setImporting(false); setStep(target) }
  const handleCancel = () => { reqIdRef.current += 1; onCancel() }

  return (
    <div className="space-y-3 rounded-md border border-border/70 bg-muted/20 p-3" data-testid="openapi-import-wizard">
      <div className="flex items-center justify-between gap-2">
        <span className="text-xs font-semibold text-foreground">Add your own API from OpenAPI</span>
        <StepBar step={step} />
      </div>
      {error && <p role="alert" className="m-0 text-xs text-destructive" data-testid="openapi-import-error">{error}</p>}
      {step === 0 && (
        <FileUploadStep
          importing={importing} fileName={fileName} hasPreview={Boolean(preview)}
          onFile={(e) => void handleFile(e)} onContinue={() => setStep(1)} onCancel={handleCancel}
        />
      )}
      {step === 1 && preview && (
        <OperationStep
          preview={preview} selectedIds={selectedOps} importing={importing}
          onToggle={toggleOp} onBack={() => goBackTo(0)} onContinue={() => void handleConfirmOps()} onCancel={handleCancel}
        />
      )}
      {step === 2 && (
        <SignInStep
          connections={connections} selectedCredId={selectedCredId}
          onSelectCred={handleSelectCred} onBack={() => goBackTo(1)} onNext={() => setStep(3)} onCancel={handleCancel}
        />
      )}
      {step === 3 && (
        <AgentsStep
          agents={agents} agentIdsInput={agentIdsInput} selectedCredId={selectedCredId} busy={busy}
          onAgentIdsChange={onAgentIdsChange} onBack={() => goBackTo(2)} onInstall={onInstall} onCancel={handleCancel}
        />
      )}
    </div>
  )
}
