/**
 * PRD-234 S4, PRD-239 S6c — what Settings → Session mode reads, and the one-line states it draws from it, as pure
 * functions: the paired computers (`GET /api/v1/cli-hosts`), the session settings (`GET /api/v1/cli-hosts/settings`:
 * where a ticket runs, the default permission mode, and the two folders the stack was started with), and the
 * `.env` lines that set those folders.
 */
import type { PermissionMode } from '@/components/settings/PermissionModePicker'
import { NO_HOSTS_SUMMARY } from './copy'
import type { HostCliInfo } from './host-clis'

export type DefaultFolder = 'projects' | 'sessions'

export interface SessionModeSettings {
  default_folder: DefaultFolder
  default_folder_explicit: boolean
  local_projects_dir: string | null
  projects_mount: string | null
  /** The deliverables root on the host (AUTOMATOS_WORKSPACE_DIR as `make up` exported it), null when unknown. */
  workspace_dir: string | null
  host_allowed_roots: string[]
  /** The workspace's default permission mode for sessions; an agent may override it. */
  permission_mode?: PermissionMode
}

/** What a save sends: one of the two choices. */
export type SessionSettingChange = Partial<Pick<SessionModeSettings, 'default_folder' | 'permission_mode'>>

export interface HostRow {
  id: string
  name: string
  status: 'pending' | 'paired' | 'revoked'
  online: boolean
  last_seen_at?: string | null
  paired_at?: string | null
  /** Every CLI the host knows, served or not, under `clis`; `providers` = the served ids. */
  capabilities?: {
    clis?: Record<string, HostCliInfo> | null
    providers?: string[] | null
  } | null
}

export interface PairingCode {
  host_id: string
  code: string
  expires_at: string
  pair_command: string
}

/** A one-line state; its tone is drawn as colour behind the words, which say the state. */
export interface FolderState {
  tone: 'ok' | 'warn' | 'muted'
  text: string
}

/** The example folder in the `.env` lines while the stack has none. */
const EXAMPLE_PROJECTS_FOLDER = '/Users/you/Development'

export const PROJECTS_ENV_LINES = (folder: string, deliverables?: string) =>
  `LOCAL_PROJECTS_DIR=${folder}\nLOCAL_PROJECTS_MOUNT=rw` + (deliverables ? `\nAUTOMATOS_WORKSPACE_DIR=${deliverables}` : '')

/** The deliverables root we suggest for a projects folder: one place, beside the repos. */
export const suggestedDeliverablesRoot = (projectsFolder: string) => `${projectsFolder.replace(/\/$/, '')}/deliverables`

const inside = (path: string, roots: readonly string[]) =>
  roots.some((root) => path === root || path.startsWith(root.replace(/\/$/, '') + '/'))

/** The `.env` lines for the folders the stack has, or the example and the suggested root. */
export function envLinesFor(settings: SessionModeSettings | undefined): string {
  const projects = settings?.local_projects_dir || EXAMPLE_PROJECTS_FOLDER
  return PROJECTS_ENV_LINES(projects, settings?.workspace_dir || suggestedDeliverablesRoot(projects))
}

/** The one-line state of the deliverables root: what API agents write and where a session with no folder runs. */
export function describeDeliverablesRoot(s: SessionModeSettings | undefined): FolderState {
  if (!s) return { tone: 'muted', text: '…' }
  if (!s.workspace_dir) {
    return {
      tone: 'muted',
      text: 'The compose default (./workspaces next to docker-compose.yml). Set AUTOMATOS_WORKSPACE_DIR in .env and start with make up to put it beside your projects.',
    }
  }
  if (!inside(s.workspace_dir, s.host_allowed_roots)) {
    return { tone: 'warn', text: `${s.workspace_dir} — mounted as the workspace root, but your CLI host does not allow it yet: run make cli-host-install again.` }
  }
  return { tone: 'ok', text: `${s.workspace_dir} — mounted as the workspace root; sessions without a folder run in sessions/<ticket> inside it.` }
}

/** The one-line state of the projects folder. */
export function describeProjectsFolder(s: SessionModeSettings | undefined): FolderState {
  if (!s) return { tone: 'muted', text: 'Checking…' }
  if (!s.local_projects_dir) return { tone: 'warn', text: 'No projects folder yet — agents can only work in the per-ticket sessions folders.' }
  const mount = s.projects_mount === 'rw' ? 'the Canvas editor can save into it' : 'read-only in the Canvas editor (LOCAL_PROJECTS_MOUNT=rw to save)'
  if (!inside(s.local_projects_dir, s.host_allowed_roots)) {
    return { tone: 'warn', text: `${s.local_projects_dir} — mounted, ${mount}, but your CLI host does not allow it yet: run make cli-host-install again.` }
  }
  return { tone: 'ok', text: `${s.local_projects_dir} — mounted, ${mount}, and your CLI host may run sessions anywhere inside it.` }
}

/** A computer's state in words. */
export function hostStateWord(host: Pick<HostRow, 'status' | 'online'>): string {
  if (host.status !== 'paired') return host.status
  return host.online ? 'connected' : 'not running'
}

type HostState = Pick<HostRow, 'status' | 'online'>

/** At least one computer finished pairing. A code given out and not used yet is not a computer. */
export function isAnyPaired(hosts: readonly HostState[]): boolean {
  return hosts.some((host) => host.status === 'paired')
}

/** The paired computers in one line (PRD-315 1.15): "2 paired, 1 online". */
export function hostsSummary(hosts: readonly HostState[]): string {
  const paired = hosts.filter((host) => host.status === 'paired')
  if (paired.length === 0) return NO_HOSTS_SUMMARY
  const online = paired.filter((host) => host.online).length
  return `${paired.length} paired, ${online === 0 ? 'none' : online} online`
}
