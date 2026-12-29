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
  type PdlcReviewBlockOn,
  type PdlcReviewBotConfig,
  type PdlcReviewSeverity,
} from '@/lib/api/pdlc-reviews'
import type { PdlcApp } from '@/lib/api/pdlc'

interface ToggleOption {
  id: string
  label: string
  description: string
}

const TRIGGER_OPTIONS: readonly ToggleOption[] = [
  { id: 'webhook', label: 'Webhook', description: 'Run automatically on PR webhook events.' },
  { id: 'reviewer_assigned', label: 'Reviewer assigned', description: 'Run when the bot is requested as reviewer.' },
  { id: 'mention', label: 'Mention', description: 'Run when mentioned in a PR comment.' },
  { id: 'poll', label: 'Poll', description: 'Run via periodic repository polling.' },
]

const LENS_OPTIONS: readonly ToggleOption[] = [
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

function extractConfigError(err: unknown, fallback: string): string {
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

function toggleValue(list: string[], value: string): string[] {
  return list.includes(value) ? list.filter((item) => item !== value) : [...list, value]
}

function CheckboxOptionGrid({
  label,
  idPrefix,
  options,
  selected,
  onToggle,
}: {
  label: string
  idPrefix: string
  options: readonly ToggleOption[]
  selected: readonly string[]
  onToggle: (id: string) => void
}) {
  return (
    <div className="space-y-2">
      <Label>{label}</Label>
      <div className="grid gap-2 sm:grid-cols-2 lg:grid-cols-4">
        {options.map((opt) => {
          const checkboxId = `${idPrefix}-${opt.id}`
          return (
            <label
              key={opt.id}
              htmlFor={checkboxId}
              className="flex items-start gap-2.5 rounded-lg border border-border p-3 cursor-pointer hover:bg-accent/40 transition-colors"
            >
              <Checkbox
                id={checkboxId}
                checked={selected.includes(opt.id)}
                onCheckedChange={() => onToggle(opt.id)}
                className="mt-0.5"
              />
              <span className="space-y-0.5">
                <span className="block text-sm font-medium text-foreground">{opt.label}</span>
                <span className="block text-xs text-muted-foreground">{opt.description}</span>
              </span>
            </label>
          )
        })}
      </div>
    </div>
  )
}

function RepoConfigLoaderBar({
  repo,
  uniqueRepos,
  loading,
  onRepoChange,
  onLoad,
}: {
  repo: string
  uniqueRepos: readonly string[]
  loading: boolean
  onRepoChange: (next: string) => void
  onLoad: () => void
}) {
  return (
    <div className="flex flex-col gap-2 sm:flex-row sm:items-end">
      <div className="flex-1 space-y-1">
        <Label htmlFor="pdlc-review-config-repo">Repository (optional)</Label>
        <Input
          id="pdlc-review-config-repo"
          list="pdlc-review-repo-suggestions"
          placeholder="owner/repo"
          value={repo}
          onChange={(e) => onRepoChange(e.target.value)}
          disabled={loading}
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
      <Button type="button" variant="outline" disabled={loading || !repo.trim()} onClick={onLoad}>
        {loading ? 'Loading...' : 'Load from repo'}
      </Button>
    </div>
  )
}

function ReviewPolicyFields({
  config,
  ignorePathsText,
  onConfigChange,
  onIgnorePathsChange,
}: {
  config: PdlcReviewBotConfig
  ignorePathsText: string
  onConfigChange: (updater: (prev: PdlcReviewBotConfig) => PdlcReviewBotConfig) => void
  onIgnorePathsChange: (next: string) => void
}) {
  return (
    <>
      <div className="grid gap-4 sm:grid-cols-3">
        <div className="space-y-1">
          <Label htmlFor="pdlc-review-min-severity">Minimum severity</Label>
          <select
            id="pdlc-review-min-severity"
            className="h-10 w-full rounded-md border border-input bg-background px-3 text-sm text-foreground"
            value={config.min_severity}
            onChange={(e) =>
              onConfigChange((prev) => ({ ...prev, min_severity: e.target.value as PdlcReviewSeverity }))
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
              onConfigChange((prev) => ({ ...prev, block_on: e.target.value as PdlcReviewBlockOn }))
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
              onConfigChange((prev) => ({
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
          onCheckedChange={(checked) => onConfigChange((prev) => ({ ...prev, auto_resolve: checked }))}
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
          onChange={(e) => onIgnorePathsChange(e.target.value)}
        />
      </div>
    </>
  )
}

function ValidatedYamlPreview({ yaml, onCopyError }: { yaml: string; onCopyError: (msg: string) => void }) {
  const [copied, setCopied] = useState(false)
  const timerRef = useRef<ReturnType<typeof setTimeout> | null>(null)

  useEffect(() => {
    return () => {
      if (timerRef.current !== null) {
        clearTimeout(timerRef.current)
        timerRef.current = null
      }
    }
  }, [])

  const handleCopy = async () => {
    try {
      await navigator.clipboard.writeText(yaml)
      setCopied(true)
      if (timerRef.current !== null) clearTimeout(timerRef.current)
      timerRef.current = setTimeout(() => {
        timerRef.current = null
        setCopied(false)
      }, 2000)
    } catch {
      onCopyError('Could not copy YAML to clipboard.')
    }
  }

  return (
    <div className="space-y-2 border-t border-border pt-4">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <span className="text-xs font-medium text-muted-foreground">
          Normalized <code className="font-mono">.automatos-review.yaml</code>
        </span>
        <Button type="button" size="sm" variant="outline" onClick={() => void handleCopy()}>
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
        <code>{yaml}</code>
      </pre>
    </div>
  )
}

function ConfigEditorHeader({ configSource }: { configSource: 'repo' | 'default' | null }) {
  return (
    <div className="space-y-1">
      <div className="flex flex-wrap items-center gap-2">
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
  )
}

function ReviewConfigForm({
  config,
  ignorePathsText,
  validating,
  statusMsg,
  errorMsg,
  onConfigChange,
  onIgnorePathsChange,
  onSubmit,
}: {
  config: PdlcReviewBotConfig
  ignorePathsText: string
  validating: boolean
  statusMsg: string | null
  errorMsg: string | null
  onConfigChange: (updater: (prev: PdlcReviewBotConfig) => PdlcReviewBotConfig) => void
  onIgnorePathsChange: (next: string) => void
  onSubmit: (event: FormEvent) => void
}) {
  return (
    <form onSubmit={onSubmit} className="space-y-4 border-t border-border pt-4">
      <CheckboxOptionGrid
        label="Triggers"
        idPrefix="pdlc-review-trigger"
        options={TRIGGER_OPTIONS}
        selected={config.triggers}
        onToggle={(id) => onConfigChange((prev) => ({ ...prev, triggers: toggleValue(prev.triggers, id) }))}
      />
      <CheckboxOptionGrid
        label="Review lenses"
        idPrefix="pdlc-review-lens"
        options={LENS_OPTIONS}
        selected={config.lenses}
        onToggle={(id) => onConfigChange((prev) => ({ ...prev, lenses: toggleValue(prev.lenses, id) }))}
      />
      <ReviewPolicyFields
        config={config}
        ignorePathsText={ignorePathsText}
        onConfigChange={onConfigChange}
        onIgnorePathsChange={onIgnorePathsChange}
      />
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
  )
}

export interface PdlcReviewConfigEditorProps {
  apps?: readonly PdlcApp[]
}

interface ReviewConfigCallbacks {
  mountedRef: { current: boolean }
  draftRevRef: { current: number }
  applyConfig: (config: PdlcReviewBotConfig, yaml: string, source?: 'repo' | 'default') => void
  setStatusMsg: (msg: string | null) => void
  setErrorMsg: (msg: string | null) => void
}

async function runRepoConfigLoad(
  repo: string,
  rev: number,
  gen: number,
  genRef: { current: number },
  setLoading: (v: boolean) => void,
  cb: ReviewConfigCallbacks,
) {
  try {
    const res = await getPdlcReviewConfig(repo)
    if (!cb.mountedRef.current || cb.draftRevRef.current !== rev) return
    cb.applyConfig(res.config, res.yaml, res.source)
    cb.setStatusMsg(
      res.source === 'repo'
        ? `Loaded .automatos-review.yaml from ${res.repo}.`
        : `No .automatos-review.yaml found in ${res.repo} — loaded defaults.`,
    )
  } catch (err) {
    if (cb.mountedRef.current && cb.draftRevRef.current === rev) {
      cb.setErrorMsg(extractConfigError(err, 'Could not load review config from repository.'))
    }
  } finally {
    if (cb.mountedRef.current && genRef.current === gen) setLoading(false)
  }
}

async function runConfigValidation(
  payload: PdlcReviewBotConfig,
  rev: number,
  gen: number,
  genRef: { current: number },
  setValidating: (v: boolean) => void,
  cb: ReviewConfigCallbacks,
) {
  try {
    const res = await validatePdlcReviewConfig({ config: payload })
    if (!cb.mountedRef.current || cb.draftRevRef.current !== rev) return
    if (!res.valid) {
      cb.setErrorMsg('Review config did not pass validation.')
      return
    }
    cb.applyConfig(res.config, res.yaml)
    cb.setStatusMsg('Configuration is valid and ready to commit as .automatos-review.yaml.')
  } catch (err) {
    if (cb.mountedRef.current && cb.draftRevRef.current === rev) {
      cb.setErrorMsg(extractConfigError(err, 'Could not validate review configuration.'))
    }
  } finally {
    if (cb.mountedRef.current && genRef.current === gen) setValidating(false)
  }
}

/** Interactive `.automatos-review.yaml` posture configurator with repo loading and server-side validation. */
export function PdlcReviewConfigEditor({ apps = [] }: PdlcReviewConfigEditorProps) {
  const uniqueRepos = Array.from(new Set(apps.map((a) => a.repository).filter(Boolean)))
  const firstRepo = uniqueRepos[0] ?? ''
  const [repo, setRepo] = useState(firstRepo)
  const repoDirtyRef = useRef(false)
  const mountedRef = useRef(true)
  const draftRevRef = useRef(0)
  const loadGenRef = useRef(0)
  const validateGenRef = useRef(0)
  const [config, setConfig] = useState<PdlcReviewBotConfig>(DEFAULT_CONFIG)
  const [ignorePathsText, setIgnorePathsText] = useState('')
  const [yamlPreview, setYamlPreview] = useState('')
  const [configSource, setConfigSource] = useState<'repo' | 'default' | null>(null)
  const [loadingRepo, setLoadingRepo] = useState(false)
  const [validating, setValidating] = useState(false)
  const [statusMsg, setStatusMsg] = useState<string | null>(null)
  const [errorMsg, setErrorMsg] = useState<string | null>(null)

  useEffect(() => {
    mountedRef.current = true
    return () => {
      mountedRef.current = false
    }
  }, [])

  useEffect(() => {
    if (!repoDirtyRef.current && firstRepo) setRepo(firstRepo)
  }, [firstRepo])

  const applyConfig = (next: PdlcReviewBotConfig, yaml: string, source?: 'repo' | 'default') => {
    setConfig(next)
    setIgnorePathsText(next.ignore_paths.join('\n'))
    setYamlPreview(yaml)
    if (source) setConfigSource(source)
  }

  const callbacks: ReviewConfigCallbacks = { mountedRef, draftRevRef, applyConfig, setStatusMsg, setErrorMsg }

  const invalidatePreview = () => {
    draftRevRef.current += 1
    setYamlPreview('')
    setStatusMsg(null)
  }

  const handleLoadFromRepo = () => {
    const cleanRepo = repo.trim()
    if (!cleanRepo) {
      setErrorMsg('Enter a repository (owner/repo) to load its config.')
      return
    }
    setLoadingRepo(true)
    setErrorMsg(null)
    setStatusMsg(null)
    void runRepoConfigLoad(cleanRepo, ++draftRevRef.current, ++loadGenRef.current, loadGenRef, setLoadingRepo, callbacks)
  }

  const handleValidate = (event: FormEvent) => {
    event.preventDefault()
    if (config.lenses.length === 0) {
      setErrorMsg('Select at least one review lens.')
      return
    }
    const payload: PdlcReviewBotConfig = {
      ...config,
      max_comments: Math.min(25, Math.max(1, Number(config.max_comments) || 1)),
      ignore_paths: parseIgnorePaths(ignorePathsText),
    }
    setValidating(true)
    setErrorMsg(null)
    setStatusMsg(null)
    void runConfigValidation(payload, draftRevRef.current, ++validateGenRef.current, validateGenRef, setValidating, callbacks)
  }

  return (
    <section
      aria-label=".automatos-review.yaml configurator"
      data-testid="pdlc-review-config-editor"
      className="rounded-xl border border-border bg-card p-4 space-y-4"
    >
      <ConfigEditorHeader configSource={configSource} />
      <RepoConfigLoaderBar
        repo={repo}
        uniqueRepos={uniqueRepos}
        loading={loadingRepo}
        onRepoChange={(next) => {
          repoDirtyRef.current = true
          setRepo(next)
        }}
        onLoad={handleLoadFromRepo}
      />
      <ReviewConfigForm
        config={config}
        ignorePathsText={ignorePathsText}
        validating={validating}
        statusMsg={statusMsg}
        errorMsg={errorMsg}
        onConfigChange={(updater) => {
          invalidatePreview()
          setConfig(updater)
        }}
        onIgnorePathsChange={(next) => {
          invalidatePreview()
          setIgnorePathsText(next)
        }}
        onSubmit={handleValidate}
      />
      {yamlPreview && <ValidatedYamlPreview yaml={yamlPreview} onCopyError={setErrorMsg} />}
    </section>
  )
}
