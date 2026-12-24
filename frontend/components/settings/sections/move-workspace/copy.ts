/**
 * PRD-273 US-273-08 — copy and category definitions for Settings → Move workspace.
 */
import type { MoveCategoryId, OverRowLimit } from '@/lib/workspace-move/api'

export interface CategoryOption {
  readonly id: MoveCategoryId
  readonly label: string
  readonly description: string
  readonly defaultOn: boolean
  readonly locked?: boolean
}

export const MOVE_CATEGORIES: readonly CategoryOption[] = Object.freeze([
  { id: 'auto', label: 'Auto & settings', description: 'Auto soul, brand kit, business profile, and personas.', defaultOn: true, locked: true },
  { id: 'agents', label: 'Agents & skills', description: 'Workspace agents, skills, teams, routing rules, and Playbooks.', defaultOn: true },
  { id: 'knowledge', label: 'Knowledge & documents', description: 'Documents, their files, knowledge items, and knowledge graphs.', defaultOn: true },
  { id: 'memory', label: 'Memory', description: 'Durable, field, and short-term memories (re-embedded on target).', defaultOn: true },
  { id: 'chats', label: 'Chats', description: 'Chat history and your chat with Auto.', defaultOn: true },
  { id: 'deliverables', label: 'Deliverables', description: 'Deliverables, templates, blog posts, and generated files.', defaultOn: true },
  { id: 'board', label: 'Board & schedules', description: 'Board tickets, agent reports, scheduled tasks, watches, and social plans.', defaultOn: false },
])

export const DEFAULT_EXPORT_CATEGORIES: readonly MoveCategoryId[] = Object.freeze(
  MOVE_CATEGORIES.filter((c) => c.defaultOn).map((c) => c.id),
)

export const MIN_PASSPHRASE_LENGTH = 12
export const PERSONAL_DATA_NOTICE =
  'Export files hold personal data (memories, chats, and documents). Download links work once and expire automatically. Credentials, API keys, connections, billing, and telemetry are never exported.'
export const NO_STORAGE_NOTICE =
  'Object storage is not configured on this install. Configure MinIO or S3 to download exports from the browser.'

/** The setting, on the install that imports, for the most rows one part of a file may have. */
const ROW_LIMIT_SETTING = 'WORKSPACE_IMPORT_MAX_ROWS_PER_TABLE'

export function overRowLimitNotice(parts: readonly OverRowLimit[]): string {
  const named = parts.map(({ part, rows }) => `${part} (${rows.toLocaleString('en')} rows)`).join(', ')
  return `An import may refuse this file. Over the limit of ${parts[0].limit.toLocaleString('en')} rows: ${named}. Raise ${ROW_LIMIT_SETTING} on the install that imports it.`
}

export const FAILED_LOAD_DETAIL = 'Could not load workspace move capabilities.'

export function categoryLabel(id: string): string {
  return MOVE_CATEGORIES.find((c) => c.id === id)?.label ?? id
}

export function formatBytes(bytes: number | null | undefined): string {
  if (bytes == null || !Number.isFinite(bytes)) return ''
  if (bytes < 1024) return `${bytes} B`
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`
}
