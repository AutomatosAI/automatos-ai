'use client'

import { useEffect, useRef, useState, type FormEvent } from 'react'

import { ErrorNote, type ErrorNoteText } from '@/components/shared'
import { Button } from '@/components/ui/button'
import { Input } from '@/components/ui/input'
import { Label } from '@/components/ui/label'
import { Textarea } from '@/components/ui/textarea'
import {
  createPdlcApp,
  detectPdlcApp,
  updatePdlcApp,
  type PdlcApp,
  type PdlcAppCreate,
  type PdlcAppDetectResult,
  type PdlcAppUpdate,
} from '@/lib/api/pdlc'
import { errorText } from '@/lib/error-text'
import {
  Wave3EditorFields,
  addWave3AdminDiffs,
  hasPrivateKeyPem,
  initialWave3State,
  mergeDetectedWave3,
  wave3CreateFields,
  type Wave3EditorState,
} from './pdlc-app-wave3-fields'
import { SaidLine } from './front/front-parts'

export interface PdlcAppEditorProps {
  existing?: PdlcApp | null
  canManage?: boolean
  onSaved: (app: PdlcApp) => void
  onCancel: () => void
}

interface EditorState extends Wave3EditorState {
  name: string
  repository: string
  folder: string
  defaultBranch: string
  setupCommand: string
  checkCommand: string
  junitReportPath: string
  sandboxImage: string
  timeoutSeconds: string
  packageMirrorUrl: string
  sensitivePathsText: string
  allowForks: boolean
  allowPublicRegistries: boolean
  mergeEnabled: boolean
  containerBuildEnabled: boolean
  dockerfilePath: string
  containerBuildContext: string
  containerBuildCommand: string
}

function initialState(app?: PdlcApp | null): EditorState {
  return {
    name: app?.name ?? '',
    repository: app?.repository ?? '',
    folder: app?.folder ?? '.',
    defaultBranch: app?.default_branch ?? 'main',
    setupCommand: app?.setup_command ?? '',
    checkCommand: app?.check_command ?? '',
    junitReportPath: app?.junit_report_path ?? '',
    sandboxImage: app?.sandbox_image ?? '',
    timeoutSeconds: app?.timeout_seconds ? String(app.timeout_seconds) : '',
    packageMirrorUrl: app?.package_mirror_url ?? '',
    sensitivePathsText: (app?.sensitive_paths ?? []).join('\n'),
    allowForks: app?.allow_forks ?? false,
    allowPublicRegistries: app?.allow_public_registries ?? false,
    mergeEnabled: app?.merge_enabled ?? false,
    containerBuildEnabled: app?.container_build_enabled ?? false,
    dockerfilePath: app?.dockerfile_path ?? '',
    containerBuildContext: app?.container_build_context ?? '',
    containerBuildCommand: app?.container_build_command ?? '',
    ...initialWave3State(app),
  }
}

function parseSensitivePaths(raw: string): string[] {
  return raw
    .split(/[\n,]/)
    .map((line) => line.trim())
    .filter(Boolean)
}

function parseTimeoutSeconds(raw: string): number | null {
  const trimmed = raw.trim()
  if (!trimmed) return null
  const num = Number(trimmed)
  return Number.isInteger(num) && num > 0 ? num : null
}

function sameList(a: readonly string[], b: readonly string[]): boolean {
  return a.length === b.length && a.every((item, idx) => item === b[idx])
}

function buildCreatePayload(form: EditorState, canManage: boolean): PdlcAppCreate {
  const payload: PdlcAppCreate = {
    name: form.name.trim(),
    repository: form.repository.trim(),
    folder: form.folder.trim() || '.',
    default_branch: form.defaultBranch.trim() || 'main',
    junit_report_path: form.junitReportPath.trim() || null,
  }
  if (!canManage) return payload
  const timeout = parseTimeoutSeconds(form.timeoutSeconds)
  return {
    ...payload,
    setup_command: form.setupCommand.trim() || null,
    check_command: form.checkCommand.trim() || null,
    sandbox_image: form.sandboxImage.trim() || null,
    ...(timeout !== null ? { timeout_seconds: timeout } : {}),
    package_mirror_url: form.packageMirrorUrl.trim() || null,
    sensitive_paths: parseSensitivePaths(form.sensitivePathsText),
    allow_forks: form.allowForks,
    allow_public_registries: form.allowPublicRegistries,
    merge_enabled: form.mergeEnabled,
    container_build_enabled: form.containerBuildEnabled,
    dockerfile_path: form.dockerfilePath.trim() || null,
    container_build_context: form.containerBuildContext.trim() || null,
    container_build_command: form.containerBuildCommand.trim() || null,
    ...wave3CreateFields(form),
  }
}

function addBuildAndMergeDiffs(payload: PdlcAppUpdate, form: EditorState, existing: PdlcApp): void {
  const dockerfile = form.dockerfilePath.trim() || null
  const buildContext = form.containerBuildContext.trim() || null
  const buildCommand = form.containerBuildCommand.trim() || null
  if (form.mergeEnabled !== Boolean(existing.merge_enabled)) payload.merge_enabled = form.mergeEnabled
  if (form.containerBuildEnabled !== Boolean(existing.container_build_enabled)) {
    payload.container_build_enabled = form.containerBuildEnabled
  }
  if (dockerfile !== (existing.dockerfile_path ?? null)) payload.dockerfile_path = dockerfile
  if (buildContext !== (existing.container_build_context ?? null)) {
    payload.container_build_context = buildContext
  }
  if (buildCommand !== (existing.container_build_command ?? null)) {
    payload.container_build_command = buildCommand
  }
}

function addAdminDiffs(payload: PdlcAppUpdate, form: EditorState, existing: PdlcApp): void {
  const setup = form.setupCommand.trim() || null
  const check = form.checkCommand.trim() || null
  const image = form.sandboxImage.trim() || null
  const mirror = form.packageMirrorUrl.trim() || null
  const timeout = parseTimeoutSeconds(form.timeoutSeconds)
  const paths = parseSensitivePaths(form.sensitivePathsText)
  if (setup !== (existing.setup_command ?? null)) payload.setup_command = setup
  if (check !== (existing.check_command ?? null)) payload.check_command = check
  if (image !== (existing.sandbox_image ?? null)) payload.sandbox_image = image
  if (timeout !== null && timeout !== existing.timeout_seconds) payload.timeout_seconds = timeout
  if (mirror !== (existing.package_mirror_url ?? null)) payload.package_mirror_url = mirror
  if (!sameList(paths, existing.sensitive_paths)) payload.sensitive_paths = paths
  if (form.allowForks !== existing.allow_forks) payload.allow_forks = form.allowForks
  if (form.allowPublicRegistries !== existing.allow_public_registries) {
    payload.allow_public_registries = form.allowPublicRegistries
  }
  addBuildAndMergeDiffs(payload, form, existing)
  addWave3AdminDiffs(payload, form, existing)
}

function buildUpdatePayload(form: EditorState, existing: PdlcApp, canManage: boolean): PdlcAppUpdate {
  const payload: PdlcAppUpdate = {}
  const name = form.name.trim()
  const branch = form.defaultBranch.trim() || 'main'
  const junit = form.junitReportPath.trim() || null
  if (name !== existing.name) payload.name = name
  if (branch !== existing.default_branch) payload.default_branch = branch
  if (junit !== (existing.junit_report_path ?? null)) payload.junit_report_path = junit
  if (canManage) addAdminDiffs(payload, form, existing)
  return payload
}

function mergeDetectedIntoForm(
  prev: EditorState,
  found: PdlcAppDetectResult,
  existing: PdlcApp | null | undefined,
): EditorState {
  const detectedPaths = Array.isArray(found.sensitive_paths) ? found.sensitive_paths : null
  const detectedTimeout =
    typeof found.timeout_seconds === 'number' && found.timeout_seconds > 0
      ? String(found.timeout_seconds)
      : prev.timeoutSeconds
  return {
    ...prev,
    name: prev.name || found.name || prev.repository.split('/').pop() || 'App',
    folder: !existing && found.folder ? found.folder : prev.folder,
    setupCommand: found.setup_command ?? prev.setupCommand,
    checkCommand: found.check_command ?? prev.checkCommand,
    junitReportPath: found.junit_report_path ?? prev.junitReportPath,
    sandboxImage: found.sandbox_image ?? prev.sandboxImage,
    timeoutSeconds: detectedTimeout,
    dockerfilePath: found.dockerfile_path ?? prev.dockerfilePath,
    containerBuildContext: found.container_build_context ?? prev.containerBuildContext,
    containerBuildCommand: found.container_build_command ?? prev.containerBuildCommand,
    sensitivePathsText: detectedPaths !== null ? detectedPaths.join('\n') : prev.sensitivePathsText,
    ...mergeDetectedWave3(prev, found),
  }
}

/** What this form would send for a repository after "Detect", with nothing typed: the short way to connect sends it. */
export function detectedAppBody(found: PdlcAppDetectResult, name: string, branch: string, canManage: boolean): PdlcAppCreate {
  const blank = { ...initialState(null), name, repository: found.repository, defaultBranch: branch }
  return buildCreatePayload(mergeDetectedIntoForm(blank, found, null), canManage)
}

function BuildAndMergeFields({
  form,
  canManage,
  patch,
}: {
  form: EditorState
  canManage: boolean
  patch: <K extends keyof EditorState>(key: K, value: EditorState[K]) => void
}) {
  return (
    <div className="space-y-3 border-t border-border pt-3">
      <p className="text-xs font-semibold text-foreground">Rootless container build (D5) &amp; workflow merge (D6)</p>
      <div className="flex flex-wrap gap-4 text-sm text-foreground">
        <label className="inline-flex items-center gap-2">
          <input
            type="checkbox"
            disabled={!canManage}
            checked={form.containerBuildEnabled}
            onChange={(e) => patch('containerBuildEnabled', e.target.checked)}
          />
          <span>Enable rootless container image build (unsigned OCI digest)</span>
        </label>
        <label className="inline-flex items-center gap-2">
          <input
            type="checkbox"
            disabled={!canManage}
            checked={form.mergeEnabled}
            onChange={(e) => patch('mergeEnabled', e.target.checked)}
          />
          <span>Allow workflow PR merge after approval (requires repo allowlist)</span>
        </label>
      </div>
      <div className="grid gap-3 sm:grid-cols-3">
        <div className="space-y-1">
          <Label htmlFor="pdlc-app-dockerfile">Dockerfile path</Label>
          <Input
            id="pdlc-app-dockerfile"
            disabled={!canManage}
            placeholder="Dockerfile"
            value={form.dockerfilePath}
            onChange={(e) => patch('dockerfilePath', e.target.value)}
          />
        </div>
        <div className="space-y-1">
          <Label htmlFor="pdlc-app-build-context">Build context</Label>
          <Input
            id="pdlc-app-build-context"
            disabled={!canManage}
            placeholder="."
            value={form.containerBuildContext}
            onChange={(e) => patch('containerBuildContext', e.target.value)}
          />
        </div>
        <div className="space-y-1">
          <Label htmlFor="pdlc-app-build-cmd">Container build command (optional)</Label>
          <Input
            id="pdlc-app-build-cmd"
            disabled={!canManage}
            placeholder="buildctl-daemonless.sh ..."
            value={form.containerBuildCommand}
            onChange={(e) => patch('containerBuildCommand', e.target.value)}
          />
        </div>
      </div>
    </div>
  )
}

function AppEditorFields({
  form,
  isExisting,
  canManage,
  patch,
  onPatchWave3,
}: {
  form: EditorState
  isExisting: boolean
  canManage: boolean
  patch: <K extends keyof EditorState>(key: K, value: EditorState[K]) => void
  onPatchWave3: (updates: Partial<Wave3EditorState>) => void
}) {
  return (
    <>
      <div className="grid gap-3 sm:grid-cols-2">
        <div className="space-y-1">
          <Label htmlFor="pdlc-app-name">App name</Label>
          <Input id="pdlc-app-name" required value={form.name} onChange={(e) => patch('name', e.target.value)} />
        </div>
        <div className="space-y-1">
          <Label htmlFor="pdlc-app-repo">Repository (owner/name)</Label>
          <Input
            id="pdlc-app-repo"
            required
            disabled={isExisting}
            placeholder="acme/checkout"
            value={form.repository}
            onChange={(e) => patch('repository', e.target.value)}
          />
        </div>
        <div className="space-y-1">
          <Label htmlFor="pdlc-app-folder">Folder</Label>
          <Input id="pdlc-app-folder" disabled={isExisting} value={form.folder} onChange={(e) => patch('folder', e.target.value)} />
        </div>
        <div className="space-y-1">
          <Label htmlFor="pdlc-app-branch">Protected branch</Label>
          <Input id="pdlc-app-branch" value={form.defaultBranch} onChange={(e) => patch('defaultBranch', e.target.value)} />
        </div>
        <div className="space-y-1">
          <Label htmlFor="pdlc-app-setup">Setup command</Label>
          <Input id="pdlc-app-setup" disabled={!canManage} value={form.setupCommand} onChange={(e) => patch('setupCommand', e.target.value)} />
        </div>
        <div className="space-y-1">
          <Label htmlFor="pdlc-app-check">Check command</Label>
          <Input id="pdlc-app-check" disabled={!canManage} value={form.checkCommand} onChange={(e) => patch('checkCommand', e.target.value)} />
        </div>
        <div className="space-y-1">
          <Label htmlFor="pdlc-app-junit">JUnit XML report path</Label>
          <Input id="pdlc-app-junit" placeholder="reports/junit.xml" value={form.junitReportPath} onChange={(e) => patch('junitReportPath', e.target.value)} />
        </div>
        <div className="space-y-1">
          <Label htmlFor="pdlc-app-image">Sandbox image</Label>
          <Input id="pdlc-app-image" disabled={!canManage} placeholder="python:3.12-slim" value={form.sandboxImage} onChange={(e) => patch('sandboxImage', e.target.value)} />
        </div>
        <div className="space-y-1">
          <Label htmlFor="pdlc-app-timeout">Check timeout (seconds)</Label>
          <Input id="pdlc-app-timeout" type="number" min={1} max={3600} disabled={!canManage} placeholder="600" value={form.timeoutSeconds} onChange={(e) => patch('timeoutSeconds', e.target.value)} />
        </div>
        <div className="space-y-1">
          <Label htmlFor="pdlc-app-mirror">Package mirror URL (optional)</Label>
          <Input id="pdlc-app-mirror" disabled={!canManage} placeholder="https://packages.internal/simple" value={form.packageMirrorUrl} onChange={(e) => patch('packageMirrorUrl', e.target.value)} />
        </div>
        <div className="space-y-1 sm:col-span-2">
          <Label htmlFor="pdlc-app-sensitive">Sensitive paths (one per line)</Label>
          <Textarea id="pdlc-app-sensitive" rows={2} disabled={!canManage} placeholder="src/ledger/&#10;reports/**" value={form.sensitivePathsText} onChange={(e) => patch('sensitivePathsText', e.target.value)} aria-describedby="pdlc-app-sensitive-help" />
          <p id="pdlc-app-sensitive-help" className="text-xs text-muted-foreground">
            Files named for payments, sign-in or personal data are sensitive already. Add what their names don&apos;t show.
          </p>
        </div>
      </div>

      <div className="flex flex-wrap gap-4 text-sm text-foreground">
        <label className="inline-flex items-center gap-2">
          <input id="pdlc-app-forks" type="checkbox" disabled={!canManage} checked={form.allowForks} onChange={(e) => patch('allowForks', e.target.checked)} />
          <span>Allow checks on pull requests from forks</span>
        </label>
        <label className="inline-flex items-center gap-2">
          <input type="checkbox" disabled={!canManage} checked={form.allowPublicRegistries} onChange={(e) => patch('allowPublicRegistries', e.target.checked)} />
          <span>Allow read-only public PyPI/npm registries (non-Enterprise)</span>
        </label>
      </div>
      <BuildAndMergeFields form={form} canManage={canManage} patch={patch} />
      <Wave3EditorFields form={form} canManage={canManage} onPatch={onPatchWave3} />

      {!canManage && (
        <p className="text-xs text-muted-foreground">
          Commands, sandbox image, timeout, mirror, forks, container build, merge policy, observability, signed release settings, and sensitive paths can only be changed by an owner or admin.
        </p>
      )}
    </>
  )
}

/** Connect a new PDLC app (with protected-branch detection) or edit an existing app's configuration. */
export function PdlcAppEditor({ existing, canManage = true, onSaved, onCancel }: PdlcAppEditorProps) {
  const [form, setForm] = useState<EditorState>(() => initialState(existing))
  const [detecting, setDetecting] = useState(false)
  const [saving, setSaving] = useState(false)
  const [notice, setNotice] = useState<string | null>(null)
  const [error, setError] = useState<ErrorNoteText | null>(null)
  const detectGenRef = useRef(0)
  const formRef = useRef(form)
  formRef.current = form

  useEffect(() => {
    detectGenRef.current += 1
    setForm(initialState(existing))
    setDetecting(false)
    setNotice(null)
    setError(null)
  }, [existing])

  const patch = <K extends keyof EditorState>(key: K, value: EditorState[K]) => {
    setForm((prev) => ({ ...prev, [key]: value }))
  }

  const patchWave3 = (updates: Partial<Wave3EditorState>) => {
    setForm((prev) => ({ ...prev, ...updates }))
  }

  const handleDetect = async () => {
    const reqRepo = form.repository.trim()
    const reqBranch = form.defaultBranch.trim() || 'main'
    const reqFolder = form.folder.trim() || '.'
    if (!reqRepo) {
      setError('Enter repository as owner/repo before detecting.')
      return
    }
    const gen = ++detectGenRef.current
    setDetecting(true)
    setError(null)
    setNotice(null)
    try {
      const found = await detectPdlcApp({ repository: reqRepo, branch: reqBranch, folder: reqFolder })
      const cur = formRef.current
      const sameTarget =
        gen === detectGenRef.current &&
        cur.repository.trim() === reqRepo &&
        (cur.defaultBranch.trim() || 'main') === reqBranch &&
        (cur.folder.trim() || '.') === reqFolder
      if (!sameTarget) return
      setForm((prev) => mergeDetectedIntoForm(prev, found, existing))
      if (existing && found.folder && found.folder !== existing.folder) {
        setNotice(`Detected configuration targets folder "${found.folder}", while this app is locked to "${existing.folder}".`)
      } else {
        setNotice('Detected configuration from protected branch.')
      }
    } catch (err) {
      if (gen === detectGenRef.current) setError(errorText(err, 'Detection failed.'))
    } finally {
      if (gen === detectGenRef.current) setDetecting(false)
    }
  }

  const handleSubmit = async (event: FormEvent) => {
    event.preventDefault()
    if (canManage && hasPrivateKeyPem(form.cosignPublicKeyPem)) {
      setError('Private keys are forbidden. Remove the private key and supply a PEM-encoded public key only.')
      return
    }
    setSaving(true)
    setError(null)
    try {
      const saved = existing
        ? await updatePdlcApp(existing.id, buildUpdatePayload(form, existing, canManage))
        : await createPdlcApp(buildCreatePayload(form, canManage))
      onSaved(saved)
    } catch (err) {
      setError(errorText(err, 'Could not save app.'))
    } finally {
      setSaving(false)
    }
  }

  return (
    <form
      onSubmit={(e) => void handleSubmit(e)}
      aria-label={existing ? `Edit ${existing.name}` : 'Connect a new app'}
      className="rounded-xl border border-border bg-card p-4 space-y-4"
    >
      <div className="flex flex-wrap items-center justify-between gap-2">
        <h3 className="text-base font-semibold text-foreground">
          {existing ? `Edit ${existing.name}` : 'Connect an app'}
        </h3>
        <Button type="button" size="sm" variant="outline" disabled={detecting} onClick={() => void handleDetect()}>
          {detecting ? 'Detecting...' : 'Detect from protected branch'}
        </Button>
      </div>

      <AppEditorFields
        form={form}
        isExisting={Boolean(existing)}
        canManage={canManage}
        patch={patch}
        onPatchWave3={patchWave3}
      />

      <SaidLine className="text-sm text-muted-foreground">{notice}</SaidLine>
      <ErrorNote error={error} className="text-sm" />

      <div className="flex flex-wrap gap-2">
        <Button type="submit" disabled={saving || detecting}>{saving ? 'Saving...' : 'Save app'}</Button>
        <Button type="button" variant="outline" onClick={onCancel}>Cancel</Button>
      </div>
    </form>
  )
}
