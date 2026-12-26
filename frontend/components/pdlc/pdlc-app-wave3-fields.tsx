'use client'

import { Input } from '@/components/ui/input'
import { Label } from '@/components/ui/label'
import { Textarea } from '@/components/ui/textarea'
import type {
  PdlcApp,
  PdlcAppCreate,
  PdlcAppDetectResult,
  PdlcAppUpdate,
  PdlcProvenanceMode,
} from '@/lib/api/pdlc'

export interface Wave3EditorState {
  runbookPath: string
  alertRulesPath: string
  alertTestCommand: string
  serviceLabelsText: string
  imageRepository: string
  provenanceMode: PdlcProvenanceMode
  cosignPublicKeyPem: string
  trustedWorkflowRef: string
  releaseExecutorName: string
  releaseTemplateName: string
  releaseDigestField: string
  releaseResource: string
  releasePathsText: string
  releasePassIf: string
  releaseWindowSeconds: string
}

const VALID_PROVENANCE_MODES: ReadonlySet<string> = new Set([
  'github_attestations',
  'cosign_key',
  'both',
])

const PRIVATE_KEY_RE = /PRIVATE\s+KEY/i

/** Returns true if the PEM input looks like it contains private key material (must never be submitted). */
export function hasPrivateKeyPem(pem: string): boolean {
  return PRIVATE_KEY_RE.test(pem)
}

function toProvenanceMode(raw: string | null | undefined, fallback: PdlcProvenanceMode): PdlcProvenanceMode {
  return raw && VALID_PROVENANCE_MODES.has(raw) ? (raw as PdlcProvenanceMode) : fallback
}

export function initialWave3State(app?: PdlcApp | null): Wave3EditorState {
  return {
    runbookPath: app?.runbook_path ?? '',
    alertRulesPath: app?.alert_rules_path ?? '',
    alertTestCommand: app?.alert_test_command ?? '',
    serviceLabelsText: (app?.service_labels ?? []).join(', '),
    imageRepository: app?.image_repository ?? '',
    provenanceMode: toProvenanceMode(app?.provenance_mode, 'github_attestations'),
    cosignPublicKeyPem: app?.cosign_public_key_pem ?? '',
    trustedWorkflowRef: app?.trusted_workflow_ref ?? '',
    releaseExecutorName: app?.release_executor_name ?? '',
    releaseTemplateName: app?.release_template_name ?? '',
    releaseDigestField: app?.release_digest_field ?? '',
    releaseResource: app?.release_resource ?? '',
    releasePathsText: (app?.release_paths ?? []).join('\n'),
    releasePassIf: app?.release_pass_if ?? '',
    releaseWindowSeconds: app?.release_window_seconds ? String(app.release_window_seconds) : '',
  }
}

function parseList(raw: string): string[] {
  return raw
    .split(/[\n,]/)
    .map((item) => item.trim())
    .filter(Boolean)
}

function parsePositiveInt(raw: string): number | null {
  const trimmed = raw.trim()
  if (!trimmed) return null
  const num = Number(trimmed)
  return Number.isInteger(num) && num > 0 ? num : null
}

function sameStringList(a: readonly string[], b: readonly string[]): boolean {
  return a.length === b.length && a.every((item, idx) => item === b[idx])
}

export function wave3CreateFields(form: Wave3EditorState): Partial<PdlcAppCreate> {
  const releaseWindow = parsePositiveInt(form.releaseWindowSeconds)
  return {
    runbook_path: form.runbookPath.trim() || null,
    alert_rules_path: form.alertRulesPath.trim() || null,
    alert_test_command: form.alertTestCommand.trim() || null,
    service_labels: parseList(form.serviceLabelsText),
    image_repository: form.imageRepository.trim() || null,
    provenance_mode: form.provenanceMode,
    cosign_public_key_pem: form.cosignPublicKeyPem.trim() || null,
    trusted_workflow_ref: form.trustedWorkflowRef.trim() || null,
    release_executor_name: form.releaseExecutorName.trim() || null,
    release_template_name: form.releaseTemplateName.trim() || null,
    release_digest_field: form.releaseDigestField.trim() || null,
    release_resource: form.releaseResource.trim() || null,
    release_paths: parseList(form.releasePathsText),
    release_pass_if: form.releasePassIf.trim() || null,
    ...(releaseWindow !== null ? { release_window_seconds: releaseWindow } : {}),
  }
}

export function addWave3AdminDiffs(payload: PdlcAppUpdate, form: Wave3EditorState, existing: PdlcApp): void {
  const runbook = form.runbookPath.trim() || null
  const alertRules = form.alertRulesPath.trim() || null
  const alertTestCmd = form.alertTestCommand.trim() || null
  const serviceLabels = parseList(form.serviceLabelsText)
  const imageRepo = form.imageRepository.trim() || null
  const cosignPem = form.cosignPublicKeyPem.trim() || null
  const workflowRef = form.trustedWorkflowRef.trim() || null
  const executor = form.releaseExecutorName.trim() || null
  const template = form.releaseTemplateName.trim() || null
  const digestField = form.releaseDigestField.trim() || null
  const resource = form.releaseResource.trim() || null
  const releasePaths = parseList(form.releasePathsText)
  const passIf = form.releasePassIf.trim() || null
  const releaseWindow = parsePositiveInt(form.releaseWindowSeconds)

  if (runbook !== (existing.runbook_path ?? null)) payload.runbook_path = runbook
  if (alertRules !== (existing.alert_rules_path ?? null)) payload.alert_rules_path = alertRules
  if (alertTestCmd !== (existing.alert_test_command ?? null)) payload.alert_test_command = alertTestCmd
  if (!sameStringList(serviceLabels, existing.service_labels ?? [])) payload.service_labels = serviceLabels
  if (imageRepo !== (existing.image_repository ?? null)) payload.image_repository = imageRepo
  if (form.provenanceMode !== (existing.provenance_mode ?? 'github_attestations')) {
    payload.provenance_mode = form.provenanceMode
  }
  if (cosignPem !== (existing.cosign_public_key_pem ?? null)) payload.cosign_public_key_pem = cosignPem
  if (workflowRef !== (existing.trusted_workflow_ref ?? null)) payload.trusted_workflow_ref = workflowRef
  if (executor !== (existing.release_executor_name ?? null)) payload.release_executor_name = executor
  if (template !== (existing.release_template_name ?? null)) payload.release_template_name = template
  if (digestField !== (existing.release_digest_field ?? null)) payload.release_digest_field = digestField
  if (resource !== (existing.release_resource ?? null)) payload.release_resource = resource
  if (!sameStringList(releasePaths, existing.release_paths ?? [])) payload.release_paths = releasePaths
  if (passIf !== (existing.release_pass_if ?? null)) payload.release_pass_if = passIf
  if (releaseWindow !== (existing.release_window_seconds ?? null)) {
    payload.release_window_seconds = releaseWindow
  }
}

export function mergeDetectedWave3(prev: Wave3EditorState, found: PdlcAppDetectResult): Wave3EditorState {
  const obs = found.observability ?? null
  const rel = found.release ?? null
  const labels = found.service_labels ?? obs?.service_labels ?? null
  const relPaths = found.release_paths ?? rel?.paths ?? null
  const relWindow = found.release_window_seconds ?? rel?.window_seconds ?? null
  return {
    runbookPath: found.runbook_path ?? obs?.runbook ?? prev.runbookPath,
    alertRulesPath: found.alert_rules_path ?? obs?.alert_rules ?? prev.alertRulesPath,
    alertTestCommand: found.alert_test_command ?? obs?.alert_test_command ?? prev.alertTestCommand,
    serviceLabelsText: Array.isArray(labels) ? labels.join(', ') : prev.serviceLabelsText,
    imageRepository: found.image_repository ?? rel?.image_repository ?? prev.imageRepository,
    provenanceMode: toProvenanceMode(found.provenance_mode ?? rel?.provenance_mode, prev.provenanceMode),
    cosignPublicKeyPem: prev.cosignPublicKeyPem,
    trustedWorkflowRef: found.trusted_workflow_ref ?? rel?.trusted_workflow_ref ?? prev.trustedWorkflowRef,
    releaseExecutorName: found.release_executor_name ?? rel?.executor ?? prev.releaseExecutorName,
    releaseTemplateName: found.release_template_name ?? rel?.template ?? prev.releaseTemplateName,
    releaseDigestField: found.release_digest_field ?? rel?.digest_field ?? prev.releaseDigestField,
    releaseResource: found.release_resource ?? rel?.resource ?? prev.releaseResource,
    releasePathsText: Array.isArray(relPaths) ? relPaths.join('\n') : prev.releasePathsText,
    releasePassIf: found.release_pass_if ?? rel?.pass_if ?? prev.releasePassIf,
    releaseWindowSeconds:
      typeof relWindow === 'number' && relWindow > 0 ? String(relWindow) : prev.releaseWindowSeconds,
  }
}

type Wave3PatchFn = <K extends keyof Wave3EditorState>(key: K, value: Wave3EditorState[K]) => void

function ObservabilityFieldsSection({
  form,
  canManage,
  patch,
}: {
  form: Wave3EditorState
  canManage: boolean
  patch: Wave3PatchFn
}) {
  return (
    <div className="space-y-3 border-t border-border pt-3">
      <p className="text-xs font-semibold text-foreground">Observability &amp; traceable checks (US-304)</p>
      <div className="grid gap-3 sm:grid-cols-2">
        <div className="space-y-1">
          <Label htmlFor="pdlc-app-runbook">Runbook path</Label>
          <Input
            id="pdlc-app-runbook"
            disabled={!canManage}
            placeholder="docs/runbook.md"
            value={form.runbookPath}
            onChange={(e) => patch('runbookPath', e.target.value)}
          />
        </div>
        <div className="space-y-1">
          <Label htmlFor="pdlc-app-alert-rules">Alert rules path</Label>
          <Input
            id="pdlc-app-alert-rules"
            disabled={!canManage}
            placeholder="monitoring/alerts"
            value={form.alertRulesPath}
            onChange={(e) => patch('alertRulesPath', e.target.value)}
          />
        </div>
        <div className="space-y-1">
          <Label htmlFor="pdlc-app-alert-cmd">Alert test command (optional)</Label>
          <Input
            id="pdlc-app-alert-cmd"
            disabled={!canManage}
            placeholder="promtool test rules monitoring/alerts/*_test.yml"
            value={form.alertTestCommand}
            onChange={(e) => patch('alertTestCommand', e.target.value)}
          />
        </div>
        <div className="space-y-1">
          <Label htmlFor="pdlc-app-service-labels">Service labels (comma-separated)</Label>
          <Input
            id="pdlc-app-service-labels"
            disabled={!canManage}
            placeholder="checkout-api, service=checkout"
            value={form.serviceLabelsText}
            onChange={(e) => patch('serviceLabelsText', e.target.value)}
          />
        </div>
      </div>
    </div>
  )
}

function ProvenanceFieldsSection({
  form,
  canManage,
  patch,
}: {
  form: Wave3EditorState
  canManage: boolean
  patch: Wave3PatchFn
}) {
  return (
    <>
      <div className="space-y-1">
        <Label htmlFor="pdlc-app-image-repo">Image repository</Label>
        <Input
          id="pdlc-app-image-repo"
          disabled={!canManage}
          placeholder="ghcr.io/acme/checkout"
          value={form.imageRepository}
          onChange={(e) => patch('imageRepository', e.target.value)}
        />
      </div>
      <div className="space-y-1">
        <Label htmlFor="pdlc-app-provenance-mode">Provenance verification mode</Label>
        <select
          id="pdlc-app-provenance-mode"
          disabled={!canManage}
          className="h-10 w-full rounded-md border border-input bg-background px-3 text-sm text-foreground disabled:opacity-50"
          value={form.provenanceMode}
          onChange={(e) => patch('provenanceMode', e.target.value as PdlcProvenanceMode)}
        >
          <option value="github_attestations">GitHub Attestations (Sigstore / Fulcio)</option>
          <option value="cosign_key">Cosign Public Key (DSSE)</option>
          <option value="both">Both GitHub Attestations and Cosign Key</option>
        </select>
      </div>
      <div className="space-y-1 sm:col-span-2">
        <Label htmlFor="pdlc-app-cosign-pem">Cosign public key PEM (optional)</Label>
        <Textarea
          id="pdlc-app-cosign-pem"
          rows={3}
          disabled={!canManage}
          className="font-mono text-xs"
          placeholder="-----BEGIN PUBLIC KEY-----&#10;...&#10;-----END PUBLIC KEY-----"
          value={form.cosignPublicKeyPem}
          onChange={(e) => patch('cosignPublicKeyPem', e.target.value)}
        />
        <p className="text-xs text-muted-foreground">
          Public key PEM only — never paste a private key. Required for Cosign key or Both provenance modes.
        </p>
        {hasPrivateKeyPem(form.cosignPublicKeyPem) && (
          <p role="alert" className="text-xs text-destructive">
            Private keys are forbidden here. Remove the private key and supply a PEM-encoded public key only.
          </p>
        )}
      </div>
      <div className="space-y-1 sm:col-span-2">
        <Label htmlFor="pdlc-app-trusted-wf">Trusted GitHub workflow ref (optional)</Label>
        <Input
          id="pdlc-app-trusted-wf"
          disabled={!canManage}
          placeholder=".github/workflows/release.yml@refs/heads/main"
          value={form.trustedWorkflowRef}
          onChange={(e) => patch('trustedWorkflowRef', e.target.value)}
        />
      </div>
    </>
  )
}

function ReleaseFieldsSection({
  form,
  canManage,
  patch,
}: {
  form: Wave3EditorState
  canManage: boolean
  patch: Wave3PatchFn
}) {
  return (
    <>
      <div className="space-y-1">
        <Label htmlFor="pdlc-app-rel-executor">Release Executor name</Label>
        <Input
          id="pdlc-app-rel-executor"
          disabled={!canManage}
          placeholder="prod-k8s-executor"
          value={form.releaseExecutorName}
          onChange={(e) => patch('releaseExecutorName', e.target.value)}
        />
      </div>
      <div className="space-y-1">
        <Label htmlFor="pdlc-app-rel-template">Release template name</Label>
        <Input
          id="pdlc-app-rel-template"
          disabled={!canManage}
          placeholder="rollout-image"
          value={form.releaseTemplateName}
          onChange={(e) => patch('releaseTemplateName', e.target.value)}
        />
      </div>
      <div className="space-y-1">
        <Label htmlFor="pdlc-app-rel-digest-field">Release digest field</Label>
        <Input
          id="pdlc-app-rel-digest-field"
          disabled={!canManage}
          placeholder="image"
          value={form.releaseDigestField}
          onChange={(e) => patch('releaseDigestField', e.target.value)}
        />
      </div>
      <div className="space-y-1">
        <Label htmlFor="pdlc-app-rel-resource">Release resource</Label>
        <Input
          id="pdlc-app-rel-resource"
          disabled={!canManage}
          placeholder="deployment/checkout-api"
          value={form.releaseResource}
          onChange={(e) => patch('releaseResource', e.target.value)}
        />
      </div>
      <div className="space-y-1">
        <Label htmlFor="pdlc-app-rel-pass-if">Release pass condition (pass_if)</Label>
        <Input
          id="pdlc-app-rel-pass-if"
          disabled={!canManage}
          placeholder="lt 0.01"
          value={form.releasePassIf}
          onChange={(e) => patch('releasePassIf', e.target.value)}
        />
      </div>
      <div className="space-y-1">
        <Label htmlFor="pdlc-app-rel-window">Release watch window (seconds)</Label>
        <Input
          id="pdlc-app-rel-window"
          type="number"
          min={1}
          max={86400}
          disabled={!canManage}
          placeholder="300"
          value={form.releaseWindowSeconds}
          onChange={(e) => patch('releaseWindowSeconds', e.target.value)}
        />
      </div>
      <div className="space-y-1 sm:col-span-2">
        <Label htmlFor="pdlc-app-rel-paths">Release paths (one per line or comma-separated)</Label>
        <Textarea
          id="pdlc-app-rel-paths"
          rows={2}
          disabled={!canManage}
          placeholder="deploy/prod/checkout.yaml"
          value={form.releasePathsText}
          onChange={(e) => patch('releasePathsText', e.target.value)}
        />
      </div>
    </>
  )
}

/** Admin-only Wave 3 configuration sections: Observability & Traceable (US-304) and Signed Build & Release (US-301/US-302). */
export function Wave3EditorFields({
  form,
  canManage,
  onPatch,
}: {
  form: Wave3EditorState
  canManage: boolean
  onPatch: (updates: Partial<Wave3EditorState>) => void
}) {
  const patch: Wave3PatchFn = (key, value) => {
    onPatch({ [key]: value } as Pick<Wave3EditorState, typeof key>)
  }
  return (
    <>
      <ObservabilityFieldsSection form={form} canManage={canManage} patch={patch} />
      <div className="space-y-3 border-t border-border pt-3">
        <p className="text-xs font-semibold text-foreground">Signed build provenance &amp; release (US-301 / US-302)</p>
        <div className="grid gap-3 sm:grid-cols-2">
          <ProvenanceFieldsSection form={form} canManage={canManage} patch={patch} />
          <ReleaseFieldsSection form={form} canManage={canManage} patch={patch} />
        </div>
      </div>
    </>
  )
}
