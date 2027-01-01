'use client'

import { useEffect, useRef, useState, type FormEvent } from 'react'
import { Check, Copy } from 'lucide-react'

import { ErrorNote, type ErrorNoteText, StatusBadge } from '@/components/shared'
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
import { errorText } from '@/lib/error-text'
import { EngineersPart, SaidLine } from './front/front-parts'

interface ToggleOption {
  id: string
  label: string
  description: string
}

const TRIGGER_OPTIONS: readonly ToggleOption[] = [
  { id: 'webhook', label: 'Webhook', description: 'The built-in review does not start from this.' },
  { id: 'reviewer_assigned', label: 'Reviewer assigned', description: 'Run when the bot is requested as reviewer (GitHub).' },
  { id: 'mention', label: 'Mention', description: 'Run when mentioned in a PR comment (GitHub).' },
  { id: 'poll', label: 'Poll', description: 'The built-in review does not start from this.' },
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
        <Label htmlFor="pdlc-review-config-repo">Where the app&apos;s code is kept (optional)</Label>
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
        {loading ? 'Loading…' : 'Load its settings'}
      </Button>
    </div>
  )
}

type ConfigUpdate = (updater: (prev: PdlcReviewBotConfig) => PdlcReviewBotConfig) => void

const SELECT_CLASS = 'h-10 w-full rounded-md border border-input bg-background px-3 text-sm text-foreground'

/** The choices a review follows that need no knowledge of code. */
function PlainChoices({ config, onConfigChange }: { config: PdlcReviewBotConfig; onConfigChange: ConfigUpdate }) {
  return (
    <>
      <div className="grid gap-4 sm:grid-cols-2">
        <div className="space-y-1">
          <Label htmlFor="pdlc-review-min-severity">Smallest problem to write on the change</Label>
          <select
            id="pdlc-review-min-severity"
            className={SELECT_CLASS}
            value={config.min_severity}
            onChange={(e) =>
              onConfigChange((prev) => ({ ...prev, min_severity: e.target.value as PdlcReviewSeverity }))
            }
          >
            <option value="nit">Very small</option>
            <option value="minor">Small</option>
            <option value="major">Serious</option>
            <option value="blocker">Very serious</option>
          </select>
        </div>
        <div className="space-y-1">
          <Label htmlFor="pdlc-review-max-comments">Most notes to write on one change (1 to 25)</Label>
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
        <div className="min-w-0 space-y-0.5">
          <Label htmlFor="pdlc-review-auto-resolve">Close old notes once the problem is gone</Label>
          <p className="text-xs text-muted-foreground">
            When a later review no longer finds a problem, its earlier note is marked as dealt with.
          </p>
        </div>
        <Switch
          id="pdlc-review-auto-resolve"
          checked={config.auto_resolve}
          onCheckedChange={(checked) => onConfigChange((prev) => ({ ...prev, auto_resolve: checked }))}
        />
      </div>
    </>
  )
}

interface EngineerChoicesProps {
  config: PdlcReviewBotConfig
  ignorePathsText: string
  onConfigChange: ConfigUpdate
  onIgnorePathsChange: (next: string) => void
}

function EngineerChoices({ config, ignorePathsText, onConfigChange, onIgnorePathsChange }: EngineerChoicesProps) {
  return (
    <>
      <p className="text-xs text-muted-foreground">
        The built-in review comments on GitHub and never fails its own check there, and it does not read the lenses below. What it finds can still hold back a check of the same change here. Only a mention or a
        reviewer request starts it by itself.
      </p>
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
      <div className="space-y-1">
        <Label htmlFor="pdlc-review-block-on">Block PR on</Label>
        <select
          id="pdlc-review-block-on"
          className={SELECT_CLASS}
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
      onCopyError('Could not copy the file.')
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
      {configSource && (
        <StatusBadge status={configSource === 'repo' ? 'info' : 'neutral'}>
          {configSource === 'repo' ? "From the app's code" : 'Usual settings'}
        </StatusBadge>
      )}
      <p className="text-sm text-muted-foreground">
        This page does not save these choices. It writes them into a settings file, which someone adds to the app&apos;s
        code. A review follows the file once it is there.
      </p>
    </div>
  )
}

interface ReviewConfigFormProps extends EngineerChoicesProps {
  validating: boolean
  statusMsg: string | null
  errorMsg: ErrorNoteText | null
  yamlPreview: string
  onCopyError: (msg: string) => void
  onSubmit: (event: FormEvent) => void
}

function ReviewConfigForm(props: ReviewConfigFormProps) {
  const { validating, statusMsg, errorMsg, yamlPreview, onCopyError, onSubmit, ...choices } = props
  return (
    <form onSubmit={onSubmit} className="space-y-4 border-t border-border pt-4">
      <PlainChoices config={choices.config} onConfigChange={choices.onConfigChange} />
      <div className="flex flex-wrap items-center gap-2">
        <Button type="submit" disabled={validating} className="h-auto min-h-[40px] whitespace-normal">
          {validating ? 'Checking…' : 'Check these choices and write the file'}
        </Button>
        <SaidLine className="text-xs text-muted-foreground">{errorMsg ? null : statusMsg}</SaidLine>
      </div>
      <ErrorNote error={errorMsg} className="text-sm" />
      <EngineersPart level={3}>
        <EngineerChoices {...choices} />
        {yamlPreview && <ValidatedYamlPreview yaml={yamlPreview} onCopyError={onCopyError} />}
      </EngineersPart>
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
  setErrorMsg: (msg: ErrorNoteText | null) => void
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
        ? `Loaded the settings from ${res.repo}.`
        : `${res.repo} has no settings file yet, so these are the usual settings.`,
    )
  } catch (err) {
    if (cb.mountedRef.current && cb.draftRevRef.current === rev) {
      cb.setErrorMsg(errorText(err, 'Could not load the settings.'))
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
      cb.setErrorMsg('These settings did not pass the check.')
      return
    }
    cb.applyConfig(res.config, res.yaml)
    cb.setStatusMsg("These choices are fine. The settings file is under Details for engineers, for someone to add to the app's code.")
  } catch (err) {
    if (cb.mountedRef.current && cb.draftRevRef.current === rev) {
      cb.setErrorMsg(errorText(err, 'Could not check these choices.'))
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
  const [errorMsg, setErrorMsg] = useState<ErrorNoteText | null>(null)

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
      setErrorMsg("Say where the app's code is kept first.")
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
      setErrorMsg('Under Details for engineers, pick at least one review lens.')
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
      aria-label="Review settings"
      data-testid="pdlc-review-config-editor"
      className="min-w-0 space-y-4"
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
        yamlPreview={yamlPreview}
        onCopyError={setErrorMsg}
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
    </section>
  )
}
