'use client'

/**
 * PRD-234 S4 — the Runtime group of an agent's Model step.
 *
 * Shared by the create wizard and the configuration modal so both offer the
 * same choice: an API model (the default — this workspace's keys or OpenRouter)
 * or the user's own CLI session on their machine (Claude Code, Codex, … — the
 * options come from the backend's registry, design §8.3). Local edition only:
 * in saas the group does not render and every agent stays `api`.
 *
 * The fields ride `Agent.configuration` (runtime / provider / model /
 * working_directory). The backend validates them (`core/cli_runtime.py`), so a
 * bad alias is refused at save, not discovered at claim.
 *
 * PRD-274: under it, a saved agent's runtime profile (Full / Lean) and memory
 * profile, in both editions (`agent-profile-fields.tsx`); they ride the same
 * configuration JSON.
 */

import { useEffect, useState } from 'react'
import { TerminalSquare } from 'lucide-react'
import type { ModelRoute } from '@/components/models/model-types'
import { isLocal } from '@/lib/auth-edition'
import { Input } from '@/components/ui/input'
import { Label } from '@/components/ui/label'
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from '@/components/ui/select'
import { PermissionModeSelect, WORKSPACE_DEFAULT, isPermissionMode } from '@/components/settings/PermissionModePicker'
import type { SessionToolGapEntry, SkillToolGap } from '@/types/session-tools'
import { useConfiguredAgentId } from './configured-agent-context'
import { loadApiClient } from './lazy-api-client'
import { AgentProfileFields } from './agent-profile-fields'
import { allowListPick } from './lean-model-allow-list-model'
import { memoryProfilePick, type MemoryProfilePick } from './memory-profile-model'
import { isRuntimeProfile, type RuntimeProfile } from './runtime-profile-model'
import { SessionToolsPanel } from './session-tools-panel'
import { sessionGroupsField } from './session-tool-groups-model'
import { useSessionToolPreview } from './use-session-tool-preview'

export type RuntimeKind = 'api' | 'cli'

export interface RuntimeFields {
  runtime: RuntimeKind
  cli_provider: string
  cli_model: string
  cli_working_directory: string
  /** PRD-239: tickets run in a git worktree of the workspace folder (a single repo), or in the folder itself (a workspace of many repos) */
  cli_worktree: boolean
  /** Manual, Edit automatically, Plan or Auto; '' = the workspace's default (Settings → Session mode) */
  cli_permission_mode: string
  /**
   * #942: the session tool groups the owner ticked. Undefined until they change a box, so an
   * untouched agent saves nothing and keeps the backend's default (every group).
   */
  cli_session_tool_groups?: string[]
  /**
   * PRD-274: Full or Lean, as the person picked it. Undefined until they choose, so an untouched
   * agent saves nothing and keeps its stored profile (absent = full).
   */
  runtime_profile?: RuntimeProfile
  /**
   * PRD-274 Wave 4: the memory profile, as the person picked it: a slug, or null to go back to
   * the workspace's default (saved as `memory_profile: null`). Undefined until they choose, so an
   * untouched agent saves nothing and keeps what it has.
   */
  memory_profile?: MemoryProfilePick
  /**
   * PRD-287 US-408: a lean agent's allowed models, as the person set them. Undefined until they change
   * the list, so an untouched agent saves nothing and keeps what it has.
   */
  model_allow_list?: ModelRoute[]
}

const DEFAULT_CLI_PROVIDER = 'claude'

export const DEFAULT_RUNTIME_FIELDS: RuntimeFields = {
  runtime: 'api',
  cli_provider: DEFAULT_CLI_PROVIDER,
  cli_model: '',
  cli_working_directory: '',
  cli_worktree: true,
  cli_permission_mode: WORKSPACE_DEFAULT,
}

/** CLI adapter design §8.3: the CLIs the backend's registry knows, and which of them an online host runs now (`GET /api/v1/cli-hosts/health`). */
export interface CliRegistryEntry {
  id: string
  label: string
  model_hint: string
  model_placeholder: string
}

export interface CliAvailability {
  registry: CliRegistryEntry[]
  providers_online: string[]
}

export interface ProviderOption {
  id: string
  label: string
  /** an online host announced it can run this CLI (installed + logged in with the operator's own plan) */
  served: boolean
  /** the line after the label when it is not served; null when it is */
  note: string | null
}

/**
 * The picker's options: every CLI the registry knows, with a note when no online host runs it;
 * the current value is kept even when the registry could not be read, so a saved agent never
 * loses its choice. Pure.
 */
export function providerOptions(avail: CliAvailability | null, current: string): ProviderOption[] {
  const registry = avail?.registry ?? []
  const online = new Set(avail?.providers_online ?? [])
  const options: ProviderOption[] = registry.map((e) => ({
    id: e.id,
    label: e.label,
    served: online.has(e.id),
    note: avail && !online.has(e.id) ? 'no online host runs it yet' : null,
  }))
  if (current && !options.some((o) => o.id === current)) {
    options.push({ id: current, label: current, served: online.has(current), note: avail ? "not in this instance's registry" : null })
  }
  return options
}

const DEFAULT_MODEL_HINT = "Blank = the CLI's default. The model must be available to your login; it is not one of the API models below."

/** Ask the backend which CLIs exist and which are served now; never throws, null until it answers. */
export function useCliAvailability(enabled: boolean): CliAvailability | null {
  const [avail, setAvail] = useState<CliAvailability | null>(null)
  useEffect(() => {
    if (!enabled) return
    let cancelled = false
    void (async () => {
      try {
        const apiClient = await loadApiClient()
        const health = await apiClient.request<{ registry?: CliRegistryEntry[]; providers_online?: string[] }>('/api/v1/cli-hosts/health')
        if (!cancelled) setAvail({ registry: health.registry ?? [], providers_online: health.providers_online ?? [] })
      } catch {
        if (!cancelled) setAvail(null)
      }
    })()
    return () => {
      cancelled = true
    }
  }, [enabled])
  return avail
}

function str(value: unknown): string {
  return typeof value === 'string' ? value : ''
}

/** Coerce a loosely-typed source (a form state, a decoded JSON) into RuntimeFields. */
export function normalizeRuntimeFields(source: object | null | undefined): RuntimeFields {
  const src = (source ?? {}) as Record<string, unknown>
  const groups = sessionGroupsField(src.cli_session_tool_groups)
  const profile = src.runtime_profile
  const memoryProfile = memoryProfilePick(src.memory_profile)
  const allowList = allowListPick(src.model_allow_list)
  return {
    ...(groups ? { cli_session_tool_groups: groups } : {}),
    ...(allowList ? { model_allow_list: allowList } : {}),
    ...(isRuntimeProfile(profile) ? { runtime_profile: profile } : {}),
    ...(memoryProfile !== undefined ? { memory_profile: memoryProfile } : {}),
    runtime: src.runtime === 'cli' ? 'cli' : 'api',
    cli_provider: str(src.cli_provider) || DEFAULT_CLI_PROVIDER,
    cli_model: str(src.cli_model),
    cli_working_directory: str(src.cli_working_directory),
    cli_worktree: src.cli_worktree !== false,
    cli_permission_mode: isPermissionMode(src.cli_permission_mode) ? src.cli_permission_mode : WORKSPACE_DEFAULT,
  }
}

/** The fields as stored on an agent's `configuration` JSON. */
export function runtimeFieldsFromConfiguration(configuration: object | null | undefined): RuntimeFields {
  const cfg = (configuration ?? {}) as Record<string, unknown>
  return normalizeRuntimeFields({
    runtime: cfg.runtime,
    cli_provider: cfg.provider,
    cli_model: cfg.model,
    cli_working_directory: cfg.working_directory,
    cli_worktree: cfg.worktree_per_ticket,
    cli_permission_mode: cfg.permission_mode,
  })
}

/** What a card shows for the runtime an agent's tickets run on. */
export interface RuntimeBadge {
  /** The CLI's label from the registry, or its id title-cased when the registry has not answered. */
  cli: string
  /** The model alias pinned on the agent ('' = the CLI's default). */
  model: string
  /** `Claude Code · fable`, or just the CLI when no model is pinned. */
  text: string
}

function titleCase(id: string): string {
  return id
    .split(/[-_\s]+/)
    .filter(Boolean)
    .map((w) => w[0].toUpperCase() + w.slice(1))
    .join(' ')
}

/**
 * The runtime line for an agent card. An api agent gets null — its model badge
 * stands. A cli agent's tickets never touch the API model on its config (the
 * runtime section says so), so the card names the CLI instead — the registry's
 * label when it has answered, the id otherwise — and the pinned model alias.
 */
export function runtimeBadge(
  configuration: object | null | undefined,
  registry?: CliRegistryEntry[] | null,
): RuntimeBadge | null {
  const fields = runtimeFieldsFromConfiguration(configuration)
  if (fields.runtime !== 'cli') return null
  const entry = registry?.find((e) => e.id === fields.cli_provider)
  const cli = entry?.label || titleCase(fields.cli_provider)
  const model = fields.cli_model.trim()
  return { cli, model, text: model ? `${cli} · ${model}` : cli }
}

/**
 * The configuration fragment to save. An api agent carries only `runtime: 'api'`;
 * a cli agent carries provider/model/working_directory, blanks as null so the
 * host falls back to the CLI's default model and its default directory, and
 * `session_tool_groups` only when the owner changed the boxes (#942). Either kind
 * carries `runtime_profile` and `memory_profile` only when the person picked one
 * (PRD-274); a `memory_profile` of null is sent as null, clearing the agent's own. A lean
 * agent's `model_allow_list` is carried only when the person changed it (PRD-287 US-408).
 * The backend merges this into the stored configuration, so a key left out keeps
 * its value.
 */
export function runtimeConfiguration(fields: RuntimeFields): Record<string, unknown> {
  const memoryProfile = memoryProfilePick(fields.memory_profile)
  const profile = {
    ...(fields.runtime_profile ? { runtime_profile: fields.runtime_profile } : {}),
    ...(memoryProfile !== undefined ? { memory_profile: memoryProfile } : {}),
    ...(fields.model_allow_list ? { model_allow_list: fields.model_allow_list.map((route) => ({ ...route })) } : {}),
  }
  if (fields.runtime !== 'cli') return { runtime: 'api', ...profile }
  return {
    runtime: 'cli',
    provider: fields.cli_provider || DEFAULT_CLI_PROVIDER,
    model: fields.cli_model.trim() || null,
    working_directory: fields.cli_working_directory.trim() || null,
    worktree_per_ticket: fields.cli_worktree,
    permission_mode: fields.cli_permission_mode || null,
    ...(fields.cli_session_tool_groups ? { session_tool_groups: [...fields.cli_session_tool_groups] } : {}),
    ...profile,
  }
}

/** PRD-239 S6: what the backend says a working directory would mean (`GET /api/v1/cli-hosts/workspace-check`). */
export interface WorkspaceCheck {
  path: string
  valid: boolean
  errors: string[]
  explorer_root: string | null
  browsable: boolean
  /** null = no paired host has announced its allowed directories yet */
  allowed: boolean | null
  allowed_roots: string[]
  projects_dir: string | null
}

export interface WorkspaceVerdict {
  tone: 'ok' | 'warn' | 'error'
  text: string
  /** The Canvas root to open when the folder is browsable. */
  canvasRoot: string | null
}

/** One line the operator can act on, from the check result. Pure. */
export function describeWorkspaceCheck(check: WorkspaceCheck): WorkspaceVerdict {
  if (!check.valid) {
    return { tone: 'error', text: check.errors[0] || 'This path cannot be used.', canvasRoot: null }
  }
  if (check.allowed === false) {
    const roots = check.allowed_roots.join(', ')
    return {
      tone: 'error',
      text: `Your CLI host may only run sessions inside: ${roots}. To allow this folder, set LOCAL_PROJECTS_DIR in the stack's .env to it (or a parent of it) and run \`make cli-host-install\` again; the Canvas explorer then shows it as projects/… too.`,
      canvasRoot: null,
    }
  }
  if (check.browsable && check.explorer_root) {
    const where = check.allowed === null ? ' (no host online to confirm it is allowed)' : ''
    return { tone: 'ok', text: `Browsable in the Canvas as ${check.explorer_root}${where}.`, canvasRoot: check.explorer_root }
  }
  const why = check.projects_dir
    ? `outside LOCAL_PROJECTS_DIR (${check.projects_dir}) and the workspace folder`
    : 'LOCAL_PROJECTS_DIR is not set on this instance'
  return {
    tone: 'warn',
    text: `Sessions can run here, but the folder is not browsable from the platform: ${why}. Deliverables stay references only.`,
    canvasRoot: null,
  }
}

const CHECK_DEBOUNCE_MS = 400

/** Ask the backend what a typed working directory means; debounced, never throws. */
function useWorkspaceCheck(path: string, enabled: boolean): { check: WorkspaceCheck | null; loading: boolean } {
  const [check, setCheck] = useState<WorkspaceCheck | null>(null)
  const [loading, setLoading] = useState(false)
  useEffect(() => {
    const trimmed = path.trim()
    if (!enabled || !trimmed) {
      setCheck(null)
      setLoading(false)
      return
    }
    let cancelled = false
    setLoading(true)
    const timer = setTimeout(() => {
      void (async () => {
        try {
          const apiClient = await loadApiClient()
          const result = await apiClient.request<WorkspaceCheck>(
            `/api/v1/cli-hosts/workspace-check?path=${encodeURIComponent(trimmed)}`,
          )
          if (!cancelled) setCheck(result)
        } catch {
          if (!cancelled) setCheck(null)
        } finally {
          if (!cancelled) setLoading(false)
        }
      })()
    }, CHECK_DEBOUNCE_MS)
    return () => {
      cancelled = true
      clearTimeout(timer)
    }
  }, [path, enabled])
  return { check, loading }
}

/* ---------------------------------------------------------------------------
 * PRD-245 S1.5 — what a ticket session of this agent can call, and what its
 * skills ask for that a session does not have.
 * ------------------------------------------------------------------------ */

/** One Automatos tool a ticket session may call (`GET /api/v1/cli-hosts/settings` → `session_tools`). */
export interface SessionTool {
  name: string
  description: string
}

/**
 * One active skill of the agent whose body calls platform tools the session does
 * not have under that name — a `kind: "skill"` entry of the agent detail's
 * `session_tool_gaps` (null for an api agent, [] when nothing is missing).
 * `instead` maps the name the skill body uses → the session tool that does the
 * same job; `tools` are the ones a session has no equivalent for. Either may be
 * empty. #942 adds `kind: "workspace"` entries, which the session tools panel shows.
 */
export type SessionToolGap = SkillToolGap

const SESSION_TOOLS_LABEL = 'Tickets for this agent can use these Automatos tools:'

/** What a gap names when it arrives without its skill name. */
const UNNAMED_SKILL = 'A skill'

/**
 * The tool line's entries: the backend's order kept (it is the order a session is
 * offered them in), nameless rows dropped, descriptions coerced for the tooltip.
 * An older backend carries no `session_tools` → [] → the line does not render. Pure.
 */
export function normalizeSessionTools(tools: unknown): SessionTool[] {
  if (!Array.isArray(tools)) return []
  return tools.flatMap((entry) => {
    const row = (entry ?? {}) as Record<string, unknown>
    const name = str(row.name).trim()
    return name ? [{ name, description: str(row.description).trim() }] : []
  })
}

/** `a` · `a` and `b` · `a`, `b` and `c` — backticked, the given order kept. */
function backticked(names: string[]): string {
  const quoted = names.map((n) => `\`${n}\``)
  if (quoted.length <= 1) return quoted.join('')
  return `${quoted.slice(0, -1).join(', ')} and ${quoted[quoted.length - 1]}`
}

/**
 * One line of help text for a skill whose body calls tools by the API agents'
 * names: what the same work is called in a session, and what a session simply
 * cannot do. Information, not an error — the agent is not broken, it will work
 * differently as a session. '' when the entry has nothing to say. Pure.
 */
export function describeSessionToolGap(gap: SessionToolGapEntry | null | undefined): string {
  if (gap?.kind === 'workspace') return ''
  const skill = str(gap?.skill).trim() || UNNAMED_SKILL
  const swaps = Object.entries((gap?.instead ?? {}) as Record<string, unknown>)
    .map(([mentioned, replacement]) => [str(mentioned).trim(), str(replacement).trim()] as const)
    .filter(([mentioned, replacement]) => Boolean(mentioned && replacement))
  const raw = gap?.tools
  const missing = (Array.isArray(raw) ? raw : []).map((name) => str(name).trim()).filter(Boolean)
  const sentences: string[] = []
  if (swaps.length) {
    const mentioned = backticked(swaps.map(([name]) => name))
    const replacements = backticked(swaps.map(([, name]) => name))
    sentences.push(`${skill} calls ${mentioned} — in a session that work is ${replacements}.`)
  }
  if (missing.length) {
    const lead = swaps.length ? 'It also calls' : `${skill} calls`
    sentences.push(`${lead} ${backticked(missing)}, which a session cannot use.`)
  }
  return sentences.join(' ')
}

/** PRD-256 F430: a gap that names a tool a session cannot use is said in the warning tone. */
export const GAP_NOTE_CLASS = 'text-xs text-muted-foreground'
export const GAP_WARNING_CLASS = 'text-xs text-[hsl(var(--warning))]'

export interface SessionGapLine {
  line: string
  /** the skill calls a tool no session of this agent has: work it will fail at, not just name differently */
  cannotUse: boolean
}

/**
 * Each skill gap's line, and whether it names a tool the agent's sessions cannot use
 * (F430: the Director's "cannot use" lines read as muted help while its posts failed).
 * Lines with nothing to say are dropped. Pure.
 */
export function sessionGapLines(gaps: SessionToolGapEntry[] | null | undefined): SessionGapLine[] {
  return (Array.isArray(gaps) ? gaps : []).flatMap((gap) => {
    const line = describeSessionToolGap(gap)
    const raw = gap?.kind === 'workspace' ? [] : gap?.tools
    const cannotUse = (Array.isArray(raw) ? raw : []).some((name) => str(name).trim())
    return line ? [{ line, cannotUse }] : []
  })
}

/**
 * The tools a session may call, from the session-mode settings. [] until the
 * backend answers, on an older backend that does not carry the field, and when
 * the call fails — the line simply does not render. Never throws.
 */
function useSessionTools(enabled: boolean): SessionTool[] {
  const [tools, setTools] = useState<SessionTool[]>([])
  useEffect(() => {
    if (!enabled) return
    let cancelled = false
    void (async () => {
      try {
        const apiClient = await loadApiClient()
        const settings = await apiClient.request<{ session_tools?: unknown }>('/api/v1/cli-hosts/settings')
        if (!cancelled) setTools(normalizeSessionTools(settings?.session_tools))
      } catch {
        if (!cancelled) setTools([])
      }
    })()
    return () => {
      cancelled = true
    }
  }, [enabled])
  return tools
}

const VERDICT_CLASS: Record<WorkspaceVerdict['tone'], string> = {
  ok: 'text-[hsl(var(--success))]',
  warn: 'text-[hsl(var(--warning))]',
  error: 'text-[hsl(var(--destructive))]',
}

interface RuntimeSectionProps {
  value: RuntimeFields
  onChange: <K extends keyof RuntimeFields>(field: K, value: RuntimeFields[K]) => void
  /**
   * PRD-245 S1.5: the agent detail's `session_tool_gaps`. A server-side fact
   * about the saved agent, not a form field, so the caller that fetched the
   * agent hands it over; the create wizard has no agent yet and passes nothing.
   */
  sessionToolGaps?: SessionToolGapEntry[] | null
}

/** The agent's workspace folder, its worktree choice, its permission mode and what the host says of the folder. */
function WorkspaceFolderField({ value, onChange }: Pick<RuntimeSectionProps, 'value' | 'onChange'>) {
  // PRD-239 S6: the verdict on the typed working directory, live.
  const { check, loading } = useWorkspaceCheck(value.cli_working_directory, isLocal && value.runtime === 'cli')
  const verdict = check ? describeWorkspaceCheck(check) : null
  return (
    <div className="space-y-1">
      <Label htmlFor="cli-working-directory" className="text-xs">Workspace folder (absolute path on your machine, inside a folder your CLI host allows)</Label>
      <Input
        id="cli-working-directory"
        placeholder="/Users/you/Development/your-workspace"
        value={value.cli_working_directory}
        onChange={(e) => onChange('cli_working_directory', e.target.value)}
      />
      <p className="text-xs text-muted-foreground">
        The CLI starts here and loads this folder&apos;s instruction files (CLAUDE.md, AGENTS.md); the Canvas explorer opens here. One repo or a whole workspace of repos — your choice. Blank = the host&apos;s default <span className="font-mono">./workspaces</span>.
      </p>
      <label className="flex items-start gap-2 text-xs text-muted-foreground" data-testid="cli-worktree">
        <input
          type="checkbox"
          className="mt-0.5"
          checked={value.cli_worktree}
          onChange={(e) => onChange('cli_worktree', e.target.checked)}
        />
        <span>
          Run each ticket in its own git worktree of this folder (your checkout stays untouched; sessions never push). Turn this off for a workspace of many repos — its own git tracks next to nothing, so a worktree would be empty. Your own sessions from the agent menu always run in the folder itself.
        </span>
      </label>
      <PermissionModeSelect
        value={value.cli_permission_mode}
        onChange={(mode) => onChange('cli_permission_mode', mode)}
      />
      {/* PRD-239 S6: what this folder means — valid, allowed by the host, browsable in the Canvas */}
      {value.cli_working_directory.trim() && (
        <p className="text-xs" data-testid="workspace-check">
          {loading && !verdict ? (
            <span className="text-muted-foreground">Checking…</span>
          ) : verdict ? (
            <span className={VERDICT_CLASS[verdict.tone]}>
              {verdict.text}
              {verdict.canvasRoot && (
                <>
                  {' '}
                  <a
                    href={`/chat?repo=${encodeURIComponent(verdict.canvasRoot)}`}
                    className="underline underline-offset-2"
                    data-testid="workspace-open-canvas"
                  >
                    Open in the Canvas
                  </a>
                </>
              )}
            </span>
          ) : (
            <span className="text-muted-foreground">Could not check this folder right now (is session mode on?).</span>
          )}
        </p>
      )}
    </div>
  )
}

/** Where the agent runs: an API model or a CLI session, and the session's fields. Local edition only. */
function RuntimeKindGroup({ value, onChange, sessionToolGaps }: RuntimeSectionProps) {
  const sessionMode = isLocal && value.runtime === 'cli'
  const avail = useCliAvailability(sessionMode)
  // PRD-245 S1.5: the Automatos tools a ticket session gets, and one line per
  // skill of this agent that calls something a session does not have.
  const sessionTools = useSessionTools(sessionMode)
  // #942: the agent's session tool groups and the workspace gaps of the selection on screen.
  const toolPreview = useSessionToolPreview(useConfiguredAgentId(), value.cli_session_tool_groups, sessionMode)
  const gapLines = sessionGapLines(sessionToolGaps)
  const provider = value.cli_provider || DEFAULT_CLI_PROVIDER
  const options = providerOptions(avail, provider)
  const entry = avail?.registry.find((e) => e.id === provider) ?? null
  if (!isLocal) return null
  return (
    <div className="space-y-4 rounded-lg border border-border/40 p-4" data-testid="runtime-section">
      <div className="flex items-center gap-2">
        <TerminalSquare className="h-4 w-4 text-[hsl(var(--agent))]" />
        <Label className="text-sm font-medium">Runtime</Label>
      </div>
      <Select
        value={value.runtime}
        onValueChange={(next) => onChange('runtime', next === 'cli' ? 'cli' : 'api')}
      >
        <SelectTrigger aria-label="Runtime">
          <SelectValue />
        </SelectTrigger>
        <SelectContent>
          <SelectItem value="api">API model (this workspace&apos;s keys or OpenRouter)</SelectItem>
          <SelectItem value="cli">CLI session (your own login, on your machine — Claude Code, Codex, …)</SelectItem>
        </SelectContent>
      </Select>

      {/* The difference that actually decides the choice. Night 1 (2026-09-18):
          every piece of work the owner graded 5/5 came from a cli agent and none
          from an api agent — because api agents cannot read the owner's files or
          other tickets, and nothing on this form said so. */}
      <div className="rounded-md border border-border/40 bg-muted/30 p-3 text-xs" data-testid="runtime-explainer">
        <p className="mb-2 font-medium text-foreground">What the choice changes</p>
        <dl className="space-y-2 text-muted-foreground">
          <div>
            <dt className="inline font-medium text-foreground">API model — </dt>
            <dd className="inline">
              runs here on the platform&apos;s keys, billed per token. It sees this workspace&apos;s
              documents, memory and its own ticket, and <strong>cannot read files on your machine
              or look at other tickets</strong>. Best for work the platform already holds the
              inputs for: writing, summarising, answering from the knowledge base.
            </dd>
          </div>
          <div>
            <dt className="inline font-medium text-foreground">CLI session — </dt>
            <dd className="inline">
              runs on your own machine under your own CLI login, so it costs no API tokens and
              <strong> can read your files, run commands and follow work across tickets</strong>.
              Needs a paired host to be online. Best for building, investigating and anything
              that has to touch a repository.
            </dd>
          </div>
        </dl>
      </div>

      {value.runtime === 'cli' && (
        <div className="space-y-3">
          <p className="text-xs text-muted-foreground">
            Tickets for this agent are run by your paired CLI host as interactive sessions of the CLI you pick,
            under your own login. The model settings below do not apply to sessions.
          </p>
          <SessionToolsPanel preview={toolPreview} value={value} onChange={onChange} sessionTools={sessionTools} savedGaps={sessionToolGaps} />
          {/* PRD-245 S1.5: the Automatos tools a session can call, when the backend has no groups to pick (#942). */}
          {!toolPreview.groups && sessionTools.length > 0 && (
            <p className="text-xs text-muted-foreground" data-testid="session-tools">
              {SESSION_TOOLS_LABEL}{' '}
              {sessionTools.map((tool, index) => (
                <span key={tool.name}>
                  {index > 0 ? ', ' : ''}
                  <code className="rounded bg-muted/50 px-1 py-0.5 font-mono" title={tool.description || undefined}>
                    {tool.name}
                  </code>
                </span>
              ))}
            </p>
          )}
          {/* PRD-245 S1.5: what this agent's own skills ask for that a session works differently on. */}
          {gapLines.length > 0 && (
            <div className="space-y-1" data-testid="session-tool-gaps">
              {gapLines.map(({ line, cannotUse }, index) => (
                <p key={`${index}-${line}`} className={cannotUse ? GAP_WARNING_CLASS : GAP_NOTE_CLASS}
                  data-tone={cannotUse ? 'warning' : 'note'}>
                  {line}
                </p>
              ))}
            </div>
          )}
          <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
            <div className="space-y-1">
              <Label htmlFor="cli-provider" className="text-xs">CLI</Label>
              <Select
                value={value.cli_provider || DEFAULT_CLI_PROVIDER}
                onValueChange={(next) => onChange('cli_provider', next)}
              >
                <SelectTrigger id="cli-provider"><SelectValue /></SelectTrigger>
                <SelectContent>
                  {options.map((o) => (
                    <SelectItem key={o.id} value={o.id}>
                      {o.label}
                      {o.note ? ` — ${o.note}` : ''}
                    </SelectItem>
                  ))}
                </SelectContent>
              </Select>
            </div>
            <div className="space-y-1">
              <Label htmlFor="cli-model" className="text-xs">Model (optional)</Label>
              <Input
                id="cli-model"
                placeholder={entry?.model_placeholder ?? "the CLI's default"}
                value={value.cli_model}
                onChange={(e) => onChange('cli_model', e.target.value)}
              />
              <p className="text-xs text-muted-foreground">{entry?.model_hint ?? DEFAULT_MODEL_HINT}</p>
            </div>
          </div>
          <WorkspaceFolderField value={value} onChange={onChange} />
        </div>
      )}
    </div>
  )
}

/**
 * The Runtime group of an agent's Model step: where it runs (local edition only), then, for a
 * saved agent, its runtime and memory profiles (both editions; PRD-274). The create wizard has no
 * agent yet, so it gets no profile choices: a new agent starts Full, on its workspace's memory.
 */
export function RuntimeSection(props: RuntimeSectionProps) {
  const agentId = useConfiguredAgentId()
  return (
    <>
      <RuntimeKindGroup {...props} />
      {agentId !== null && <AgentProfileFields agentId={agentId} value={props.value} onChange={props.onChange} />}
    </>
  )
}

export default RuntimeSection
