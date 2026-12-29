'use client'

import { useEffect, useRef, useState, type FormEvent } from 'react'
import { Check, Copy, FileCode2 } from 'lucide-react'

import { StatusBadge } from '@/components/shared'
import { Button } from '@/components/ui/button'
import { Checkbox } from '@/components/ui/checkbox'
import { Input } from '@/components/ui/input'
import { Label } from '@/components/ui/label'
import { Switch } from '@/components/ui/switch'
import { Textarea } from '@/components/ui/textarea'
import {
  getPdlcReviewConfig,
  validatePdlcReviewConfig,
  type PdlcApp,
  type PdlcReviewBlockOn,
  type PdlcReviewBotConfig,
  type PdlcReviewSeverity,
} from '@/lib/api/pdlc'

const TRIGGER_OPTIONS: ReadonlyArray<{ id: string; label: string; description: string }> = [
  { id: 'webhook', label: 'Webhook', description: 'Run automatically on PR webhook events.' },
  { id: 'reviewer_assigned', label: 'Reviewer assigned', description: 'Run when the bot is requested as reviewer.' },
  { id: 'mention', label: 'Mention', description: 'Run when mentioned in a PR comment.' },
  { id: 'poll', label: 'Poll', description: 'Run via periodic repository polling.' },
]

const LENS_OPTIONS: ReadonlyArray<{ id: string; label: string; description: string }> = [
  { id: 'correctness', label: 'Correctness', description: 'Edge cases, state bugs, and contract mismatches.' },
  { id: 'appsec', label: 'AppSec', description: 'Auth, injection, secrets, and supply-chain checks.' },
  { id: 'sre', label: 'SRE', description: 'Timeouts, retries, alerts, and operational resilience.' },
  { id: 'performance', label: 'Performance', description: 'Hot paths, N+1 queries, and memory regressions.' },
]

const DEFAULT_CONFIG: PdlcReviewBotConfig = {
  enabled: true,
  triggers: ['webhook'],
  lenses: ['correctness', 'appsec'],
  min_severity: 'minor',
  block_on: 'none',
  ignore_paths: [],
  max_comments: 15,
  auto_resolve: true,
  check_name: 'automatos/pr-review',
}

function extractErrorMessage(err: unknown, fallback: string): string {
  if (err && typeof err === 'object') {
    const rec = err as { body?: unknown; detail?: unknown; message?: unknown }
    const detail =
      rec.body && typeof rec.body === 'object' && 'detail' in rec.body
        ? (rec.body as { detail: unknown }).detail
        : rec.detail
    if (typeof detail === 'string' && detail.trim()) return detail
    if (detail && typeof detail === 'object' && 'message' in detail) {
      const msg = (detail as { message: unknown }).message
      if (typeof msg === 'string' && msg.trim()) return msg
    }
    if (typeof rec.message === 'string' && rec.message.trim()) return rec.message
  }
  return fallback
}

function parseIgnorePaths(raw: string): string[] {
  return raw
    .split('\n')
    .map((line) => line.trim())
    .filter((line) => line.length > 0)
}

export interface PdlcReviewConfigEditorProps {
  apps?: readonly PdlcApp[]
}

/** Interactive `.automatos-review.yaml` posture configurator with repo loading and server-side validation. */
export function PdlcReviewConfigEditor({ apps = [] }: PdlcReviewConfigEditorProps) {
  const uniqueRepos = Array.from(new Set(apps.map((a) => a.repository).filter(Boolean)))
  const firstRepo = uniqueRepos[0] ?? ''
  const [repo, setRepo] = useState(firstRepo)
  const repoDirtyRef = useRef(false)
  const mountedRef = useRef(true)
  const [config, setConfig] = useState<PdlcReviewBotConfig>(DEFAULT_CONFIG)
  const [ignorePathsText, setIgnorePathsText] = useState('')
  const [yamlPreview, setYamlPreview] = useState('')
  const [configSource, setConfigSource] = useState<'repo' | 'default' | null>(null)
  const [loadingRepo, setLoadingRepo] = useState(false)
  const [validating, setValidating] = useState(false)
  const [copied, setCopied] = useState(false)
  const [statusMsg, setStatusMsg] = useState<string | null>(null)
  const [errorMsg, setErrorMsg] = useState<string | null>(null)
  const copyTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null)

  useEffect(() => {
    mountedRef.current = true
    return () => {
      mountedRef.current = false
      if (copyTimerRef.current !== null) {
        clearTimeout(copyTimerRef.current)
        copyTimerRef.current = null
      }
    }
  }, [])

  useEffect(() => {
    if (!repoDirtyRef.current && firstRepo) {
      setRepo(firstRepo)
    }
  }, [firstRepo])

  const toggleTrigger = (trigger: string) => {
    setConfig((prev) => {
      const exists = prev.triggers.includes(trigger)
      const next = exists ? prev.triggers.filter((t) => t !== trigger) : [...prev.triggers, trigger]
      return { ...prev, triggers: next }
    })
  }

  const toggleLens = (lens: string) => {
    setConfig((prev) => {
      const exists = prev.lenses.includes(lens)
      const next = exists ? prev.lenses.filter((l) => l !== lens) : [...prev.lenses, lens]
      return { ...prev, lenses: next }
    })
  }

  const handleLoadFromRepo = async () => {
    const cleanRepo = repo.trim()
    if (!cleanRepo) {
      setErrorMsg('Enter a repository (owner/repo) to load its config.')
      return
    }
    setLoadingRepo(true)
    setErrorMsg(null)
    setStatusMsg(null)
    try {
      const res = await getPdlcReviewConfig(cleanRepo)
      if (!mountedRef.current) return
      setConfig(res.config)
      setIgnorePathsText(res.config.ignore_paths.join('\n'))
      setYamlPreview(res.yaml)
      setConfigSource(res.source)
      setStatusMsg(
        res.source === 'repo'
          ? `Loaded .automatos-review.yaml from ${res.repo}.`
          : `No .automatos-review.yaml found in ${res.repo} — loaded defaults.`,
      )
    } catch (err) {
      if (mountedRef.current) {
        setErrorMsg(extractErrorMessage(err, 'Could not load review config from repository.'))
      }
    } finally {
      if (mountedRef.current) setLoadingRepo(false)
    }
  }

  const handleValidate = async (event: FormEvent) => {
    event.preventDefault()
    if (config.lenses.length === 0) {
      setErrorMsg('Select at least one review lens.')
      return
    }
    const clampedMax = Math.min(25, Math.max(1, Number(config.max_comments) || 1))
    const payload: PdlcReviewBotConfig = {
      ...config,
      max_comments: clampedMax,
      ignore_paths: parseIgnorePaths(ignorePathsText),
    }
    setValidating(true)
    setErrorMsg(null)
    setStatusMsg(null)
    try {
      const res = await validatePdlcReviewConfig({ config: payload })
      if (!mountedRef.current) return
      if (!res.valid) {
        setErrorMsg('Review config did not pass validation.')
        return
      }
      setConfig(res.config)
      setIgnorePathsText(res.config.ignore_paths.join('\n'))
      setYamlPreview(res.yaml)
      setStatusMsg('Configuration is valid and ready to commit as .automatos-review.yaml.')
    } catch (err) {
      if (mountedRef.current) {
        setErrorMsg(extractErrorMessage(err, 'Could not validate review configuration.'))
      }
    } finally {
      if (mountedRef.current) setValidating(false)
    }
  }

  const handleCopyYaml = async () => {
    if (!yamlPreview) return
    try {
      await navigator.clipboard.writeText(yamlPreview)
      setCopied(true)
      if (copyTimerRef.current !== null) clearTimeout(copyTimerRef.current)
      copyTimerRef.current = setTimeout(() => {
        copyTimerRef.current = null
        setCopied(false)
      }, 2000)
    } catch {
      setErrorMsg('Could not copy YAML to clipboard.')
    }
  }

  return (
    <section
      aria-label=".automatos-review.yaml configurator"
      data-testid="pdlc-review-config-editor"
      className="rounded-xl border border-border bg-card p-4 space-y-4"
    >
      <div className="flex flex-wrap items-start justify-between gap-2">
        <div className="space-y-1">
          <div className="flex items-center gap-2">
            <FileCode2 className="h-4 w-4 text-muted-foreground" aria-hidden="true" />
            <h3 className="text-base font-semibold text-foreground">
              <code className="font-mono text-sm">.automatos-review.yaml</code> Posture Configurator
            </h3>
            {configSource && (
              <StatusBadge status={configSource === 'repo' ? 'info' : 'neutral'}>
                {configSource === 'repo' ? 'Repo config' : 'Default config'}
              </StatusBadge>
            )}
          </div>
          <p className="text-xs text-muted-foreground">
            Load an existing repository configuration or adjust lenses, blocking threshold, and path ignores to generate a validated YAML file.
          </p>
        </div>
      </div>

      <div className="flex flex-col gap-2 sm:flex-row sm:items-end">
        <div className="flex-1 space-y-1">
          <Label htmlFor="pdlc-review-config-repo">Repository (optional)</Label>
          <Input
            id="pdlc-review-config-repo"
            list="pdlc-review-repo-suggestions"
            placeholder="owner/repo"
            value={repo}
            onChange={(e) => {
              repoDirtyRef.current = true
              setRepo(e.target.value)
            }}
            disabled={loadingRepo}
            className="font-mono text-sm"
          />
          {uniqueRepos.length > 0 && (
            <datalist id="pdlc-review-repo-suggestions">
              {uniqueRepos.map((item) => (
                <option key={item} value={item}>
                  {item}
                </option>
              ))}
            </datalist>
          )}
        </div>
        <Button
          type="button"
          variant="outline"
          disabled={loadingRepo || !repo.trim()}
          onClick={() => void handleLoadFromRepo()}
        >
          {loadingRepo ? 'Loading...' : 'Load from repo'}
        </Button>
      </div>

      <form onSubmit={(e) => void handleValidate(e)} className="space-y-4 border-t border-border pt-4">
        <div className="space-y-2">
          <Label>Triggers</Label>
          <div className="grid gap-2 sm:grid-cols-2 lg:grid-cols-4">
            {TRIGGER_OPTIONS.map((trigger) => {
              const checked = config.triggers.includes(trigger.id)
              const checkboxId = `pdlc-review-trigger-${trigger.id}`
              return (
                <label
                  key={trigger.id}
                  htmlFor={checkboxId}
                  className="flex items-start gap-2.5 rounded-lg border border-border p-3 cursor-pointer hover:bg-accent/40 transition-colors"
                >
                  <Checkbox
                    id={checkboxId}
                    checked={checked}
                    onCheckedChange={() => toggleTrigger(trigger.id)}
                    className="mt-0.5"
                  />
                  <span className="space-y-0.5">
                    <span className="block text-sm font-medium text-foreground">{trigger.label}</span>
                    <span className="block text-xs text-muted-foreground">{trigger.description}</span>
                  </span>
                </label>
              )
            })}
          </div>
        </div>

        <div className="space-y-2">
          <Label>Review lenses</Label>
          <div className="grid gap-2 sm:grid-cols-2 lg:grid-cols-4">
            {LENS_OPTIONS.map((lens) => {
              const checked = config.lenses.includes(lens.id)
              const checkboxId = `pdlc-review-lens-${lens.id}`
              return (
                <label
                  key={lens.id}
                  htmlFor={checkboxId}
                  className="flex items-start gap-2.5 rounded-lg border border-border p-3 cursor-pointer hover:bg-accent/40 transition-colors"
                >
                  <Checkbox
                    id={checkboxId}
                    checked={checked}
                    onCheckedChange={() => toggleLens(lens.id)}
                    className="mt-0.5"
                  />
                  <span className="space-y-0.5">
                    <span className="block text-sm font-medium text-foreground">{lens.label}</span>
                    <span className="block text-xs text-muted-foreground">{lens.description}</span>
                  </span>
                </label>
              )
            })}
          </div>
        </div>

        <div className="grid gap-4 sm:grid-cols-3">
          <div className="space-y-1">
            <Label htmlFor="pdlc-review-min-severity">Minimum severity</Label>
            <select
              id="pdlc-review-min-severity"
              className="h-10 w-full rounded-md border border-input bg-background px-3 text-sm text-foreground"
              value={config.min_severity}
              onChange={(e) =>
                setConfig((prev) => ({ ...prev, min_severity: e.target.value as PdlcReviewSeverity }))
              }
            >
              <option value="nit">nit</option>
              <option value="minor">minor</option>
              <option value="major">major</option>
              <option value="blocker">blocker</option>
            </select>
          </div>

          <div className="space-y-1">
            <Label htmlFor="pdlc-review-block-on">Block PR on</Label>
            <select
              id="pdlc-review-block-on"
              className="h-10 w-full rounded-md border border-input bg-background px-3 text-sm text-foreground"
              value={config.block_on}
              onChange={(e) =>
                setConfig((prev) => ({ ...prev, block_on: e.target.value as PdlcReviewBlockOn }))
              }
            >
              <option value="none">none</option>
              <option value="blocker">blocker</option>
              <option value="major">major</option>
            </select>
          </div>

          <div className="space-y-1">
            <Label htmlFor="pdlc-review-max-comments">Max comments (1–25)</Label>
            <Input
              id="pdlc-review-max-comments"
              type="number"
              min={1}
              max={25}
              value={config.max_comments}
              onChange={(e) =>
                setConfig((prev) => ({
                  ...prev,
                  max_comments: e.target.value === '' ? 1 : Number(e.target.value),
                }))
              }
            />
          </div>
        </div>

        <div className="flex flex-wrap items-center justify-between gap-3 rounded-lg border border-border p-3">
          <div className="space-y-0.5">
            <Label htmlFor="pdlc-review-auto-resolve">Auto-resolve stale threads</Label>
            <p className="text-xs text-muted-foreground">
              Automatically resolve previous review threads once new commits fix the finding.
            </p>
          </div>
          <Switch
            id="pdlc-review-auto-resolve"
            checked={config.auto_resolve}
            onCheckedChange={(checked) => setConfig((prev) => ({ ...prev, auto_resolve: checked }))}
          />
        </div>

        <div className="space-y-1">
          <Label htmlFor="pdlc-review-ignore-paths">Ignore paths (one glob per line)</Label>
          <Textarea
            id="pdlc-review-ignore-paths"
            rows={3}
            className="font-mono text-xs"
            placeholder={'docs/**\n**/*.generated.ts'}
            value={ignorePathsText}
            onChange={(e) => setIgnorePathsText(e.target.value)}
          />
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <Button type="submit" disabled={validating}>
            {validating ? 'Validating...' : 'Validate & Generate YAML'}
          </Button>
          {statusMsg && !errorMsg && (
            <p role="status" className="text-xs text-muted-foreground">
              {statusMsg}
            </p>
          )}
        </div>
        {errorMsg && (
          <p role="alert" className="text-sm text-destructive">
            {errorMsg}
          </p>
        )}
      </form>

      {yamlPreview && (
        <div className="space-y-2 border-t border-border pt-4">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <span className="text-xs font-medium text-muted-foreground">
              Normalized <code className="font-mono">.automatos-review.yaml</code>
            </span>
            <Button
              type="button"
              size="sm"
              variant="outline"
              onClick={() => void handleCopyYaml()}
            >
              {copied ? (
                <>
                  <Check className="mr-1.5 h-3.5 w-3.5" aria-hidden="true" />
                  Copied!
                </>
              ) : (
                <>
                  <Copy className="mr-1.5 h-3.5 w-3.5" aria-hidden="true" />
                  Copy .automatos-review.yaml
                </>
              )}
            </Button>
          </div>
          <pre
            data-testid="pdlc-review-yaml-preview"
            className="overflow-x-auto rounded-lg border border-border bg-muted/40 p-3 font-mono text-xs text-foreground"
          >
            <code>{yamlPreview}</code>
          </pre>
        </div>
      )}
    </section>
  )
}
