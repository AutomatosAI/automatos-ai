/**
 * PRD-318 US-301.2 — "Somewhere else" destinations for unified `/tools` search.
 *
 * Maps common service/protocol terms ("postgres", "telegram", "openai", "ssh", etc.) to the
 * Automatos page where they actually connect. Respects page-level access rules from
 * `lib/settings/sections.ts` so an editor or viewer is never given a link to a page they cannot
 * open (e.g. `Settings → Credentials` is managers-only).
 */
import { settingsSectionHref } from '@/lib/settings/sections'

export interface OtherPlaceSpec {
  readonly id: 'knowledge' | 'channels' | 'models' | 'credentials'
  readonly label: string
  readonly description: string
  readonly href: string
  /** True when only owners/admins can open this page at all (`readBy: 'manager'`). */
  readonly managersOnly: boolean
  /** True when editors/viewers can view the page read-only, while only admins can add/edit (`changedBy: 'manager'`). */
  readonly managedByAdmin: boolean
  readonly keywords: readonly string[]
}

export interface OtherPlaceMatch {
  readonly id: OtherPlaceSpec['id']
  readonly label: string
  readonly description: string
  /** Null when the current person cannot open the destination page (editor/viewer on a managers-only page). */
  readonly href: string | null
  readonly accessNote: string | null
  readonly matchedKeyword: string
}

export const OTHER_PLACES: readonly OtherPlaceSpec[] = Object.freeze([
  {
    id: 'knowledge',
    label: 'Knowledge Base',
    description: 'Connect PostgreSQL and MySQL databases, upload documents, or index code repositories.',
    href: '/documents',
    managersOnly: false,
    managedByAdmin: false,
    keywords: [
      'postgres', 'postgresql', 'pg', 'mysql', 'mariadb', 'database', 'databases', 'db', 'sql',
      'document', 'documents', 'pdf', 'csv', 'knowledge', 'code graph',
    ],
  },
  {
    id: 'channels',
    label: 'Settings → Channels',
    description: 'Connect chat channels where people reach Auto: Telegram, WhatsApp, Discord, Slack, or Teams.',
    href: settingsSectionHref('channels'),
    managersOnly: false,
    managedByAdmin: true,
    keywords: [
      'telegram', 'whatsapp', 'discord', 'teams', 'sms', 'twilio',
      'channel', 'channels', 'chat channel', 'messaging',
    ],
  },
  {
    id: 'models',
    label: 'Settings → Models',
    description: 'Configure AI model providers and API keys: OpenAI, Anthropic, Google Gemini, AWS Bedrock, OpenRouter, Ollama.',
    href: settingsSectionHref('models'),
    managersOnly: false,
    managedByAdmin: true,
    keywords: [
      'openai', 'gpt', 'chatgpt', 'anthropic', 'claude', 'gemini', 'vertex',
      'bedrock', 'ollama', 'deepseek', 'mistral', 'groq', 'openrouter',
      'llm', 'model', 'models', 'ai model', 'embeddings',
    ],
  },
  {
    id: 'credentials',
    label: 'Settings → Credentials',
    description: 'Manage SSH, SFTP, database, telemetry, and custom connector sign-ins.',
    href: settingsSectionHref('credentials'),
    managersOnly: true,
    managedByAdmin: true,
    keywords: ['ssh', 'sftp', 'credential', 'credentials', 'vault', 'sign-in'],
  },
])

function escapeRegex(text: string): string {
  return text.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')
}

export function matchesTerm(needle: string, term: string): boolean {
  if (needle === term) return true
  if (needle.length >= 3 && term.startsWith(needle)) return true
  return new RegExp(`(?:^|[^a-z0-9])${escapeRegex(term)}(?:$|[^a-z0-9])`).test(needle)
}

function findMatchedKeyword(needle: string, keywords: readonly string[]): string | null {
  for (const kw of keywords) {
    if (matchesTerm(needle, kw)) return kw
  }
  return null
}

/**
 * Find destinations outside `/tools` matching `query`.
 * When `canManage` is false, `managersOnly` destinations keep `href: null` so non-admins are
 * never sent to a page they cannot open.
 */
export function matchOtherPlaces(query: string, { canManage }: { readonly canManage: boolean }): OtherPlaceMatch[] {
  const needle = query.trim().toLowerCase()
  if (needle.length < 2) return []

  const matches: OtherPlaceMatch[] = []
  for (const place of OTHER_PLACES) {
    const matchedKeyword = findMatchedKeyword(needle, place.keywords)
    if (!matchedKeyword) continue
    const canOpen = !place.managersOnly || canManage
    const accessNote = !canOpen
      ? 'Ask an owner or admin to open this in Settings.'
      : (!canManage && place.managedByAdmin ? 'View-only for your role; ask an owner or admin to connect.' : null)
    matches.push({
      id: place.id,
      label: place.label,
      description: place.description,
      href: canOpen ? place.href : null,
      accessNote,
      matchedKeyword,
    })
  }
  return matches
}
