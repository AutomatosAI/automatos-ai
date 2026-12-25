'use client'

import { useState, type FormEvent } from 'react'

import { Button } from '@/components/ui/button'
import { Input } from '@/components/ui/input'
import { Label } from '@/components/ui/label'
import { Textarea } from '@/components/ui/textarea'
import { createPdlcApp, detectPdlcApp, updatePdlcApp, type PdlcApp } from '@/lib/api/pdlc'

export interface PdlcAppEditorProps {
  existing?: PdlcApp | null
  onSaved: (app: PdlcApp) => void
  onCancel: () => void
}

interface EditorState {
  name: string
  repository: string
  folder: string
  defaultBranch: string
  setupCommand: string
  checkCommand: string
  junitReportPath: string
  sandboxImage: string
  packageMirrorUrl: string
  sensitivePathsText: string
  allowForks: boolean
  allowPublicRegistries: boolean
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
    packageMirrorUrl: app?.package_mirror_url ?? '',
    sensitivePathsText: (app?.sensitive_paths ?? []).join('\n'),
    allowForks: app?.allow_forks ?? false,
    allowPublicRegistries: app?.allow_public_registries ?? false,
  }
}

function parseSensitivePaths(raw: string): string[] {
  return raw
    .split(/[\n,]/)
    .map((line) => line.trim())
    .filter(Boolean)
}

function failText(err: unknown, fallback: string): string {
  if (err && typeof err === 'object' && 'message' in err) {
    return String((err as { message: unknown }).message)
  }
  return fallback
}

function AppEditorFields({
  form,
  isExisting,
  patch,
}: {
  form: EditorState
  isExisting: boolean
  patch: <K extends keyof EditorState>(key: K, value: EditorState[K]) => void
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
          <Input id="pdlc-app-setup" value={form.setupCommand} onChange={(e) => patch('setupCommand', e.target.value)} />
        </div>
        <div className="space-y-1">
          <Label htmlFor="pdlc-app-check">Check command</Label>
          <Input id="pdlc-app-check" value={form.checkCommand} onChange={(e) => patch('checkCommand', e.target.value)} />
        </div>
        <div className="space-y-1">
          <Label htmlFor="pdlc-app-junit">JUnit XML report path</Label>
          <Input id="pdlc-app-junit" placeholder="reports/junit.xml" value={form.junitReportPath} onChange={(e) => patch('junitReportPath', e.target.value)} />
        </div>
        <div className="space-y-1">
          <Label htmlFor="pdlc-app-image">Sandbox image</Label>
          <Input id="pdlc-app-image" placeholder="python:3.12-slim" value={form.sandboxImage} onChange={(e) => patch('sandboxImage', e.target.value)} />
        </div>
        <div className="space-y-1 sm:col-span-2">
          <Label htmlFor="pdlc-app-mirror">Package mirror URL (optional)</Label>
          <Input id="pdlc-app-mirror" placeholder="https://packages.internal/simple" value={form.packageMirrorUrl} onChange={(e) => patch('packageMirrorUrl', e.target.value)} />
        </div>
        <div className="space-y-1 sm:col-span-2">
          <Label htmlFor="pdlc-app-sensitive">Sensitive paths (one per line)</Label>
          <Textarea id="pdlc-app-sensitive" rows={2} placeholder="auth/&#10;billing/**" value={form.sensitivePathsText} onChange={(e) => patch('sensitivePathsText', e.target.value)} />
        </div>
      </div>

      <div className="flex flex-wrap gap-4 text-sm text-foreground">
        <label className="inline-flex items-center gap-2">
          <input type="checkbox" checked={form.allowForks} onChange={(e) => patch('allowForks', e.target.checked)} />
          <span>Allow checks on pull requests from forks</span>
        </label>
        <label className="inline-flex items-center gap-2">
          <input type="checkbox" checked={form.allowPublicRegistries} onChange={(e) => patch('allowPublicRegistries', e.target.checked)} />
          <span>Allow read-only public PyPI/npm registries (non-Enterprise)</span>
        </label>
      </div>
    </>
  )
}

/** Connect a new PDLC app (with protected-branch detection) or edit an existing app's configuration. */
export function PdlcAppEditor({ existing, onSaved, onCancel }: PdlcAppEditorProps) {
  const [form, setForm] = useState<EditorState>(() => initialState(existing))
  const [detecting, setDetecting] = useState(false)
  const [saving, setSaving] = useState(false)
  const [notice, setNotice] = useState<string | null>(null)
  const [error, setError] = useState<string | null>(null)

  const patch = <K extends keyof EditorState>(key: K, value: EditorState[K]) => {
    setForm((prev) => ({ ...prev, [key]: value }))
  }

  const handleDetect = async () => {
    if (!form.repository.trim()) {
      setError('Enter repository as owner/repo before detecting.')
      return
    }
    setDetecting(true)
    setError(null)
    setNotice(null)
    try {
      const found = await detectPdlcApp({
        repository: form.repository.trim(),
        branch: form.defaultBranch.trim() || 'main',
        folder: form.folder.trim() || '.',
      })
      setForm((prev) => ({
        ...prev,
        name: prev.name || found.name || prev.repository.split('/').pop() || 'App',
        setupCommand: found.setup_command ?? prev.setupCommand,
        checkCommand: found.check_command ?? prev.checkCommand,
        junitReportPath: found.junit_report_path ?? prev.junitReportPath,
        sandboxImage: found.sandbox_image ?? prev.sandboxImage,
      }))
      setNotice('Detected configuration from protected branch.')
    } catch (err) {
      setError(failText(err, 'Detection failed.'))
    } finally {
      setDetecting(false)
    }
  }

  const handleSubmit = async (event: FormEvent) => {
    event.preventDefault()
    setSaving(true)
    setError(null)
    const shared = {
      name: form.name.trim(),
      default_branch: form.defaultBranch.trim() || 'main',
      setup_command: form.setupCommand.trim() || null,
      check_command: form.checkCommand.trim() || null,
      junit_report_path: form.junitReportPath.trim() || null,
      sandbox_image: form.sandboxImage.trim() || null,
      package_mirror_url: form.packageMirrorUrl.trim() || null,
      sensitive_paths: parseSensitivePaths(form.sensitivePathsText),
      allow_forks: form.allowForks,
      allow_public_registries: form.allowPublicRegistries,
    }
    try {
      const saved = existing
        ? await updatePdlcApp(existing.id, shared)
        : await createPdlcApp({
            ...shared,
            repository: form.repository.trim(),
            folder: form.folder.trim() || '.',
          })
      onSaved(saved)
    } catch (err) {
      setError(failText(err, 'Could not save app.'))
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

      <AppEditorFields form={form} isExisting={Boolean(existing)} patch={patch} />

      {notice && <p role="status" className="text-sm text-muted-foreground">{notice}</p>}
      {error && <p role="alert" className="text-sm text-destructive">{error}</p>}

      <div className="flex flex-wrap gap-2">
        <Button type="submit" disabled={saving}>{saving ? 'Saving...' : 'Save app'}</Button>
        <Button type="button" variant="outline" onClick={onCancel}>Cancel</Button>
      </div>
    </form>
  )
}
