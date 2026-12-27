'use client'

/**
 * PRD-293 US-407 & PRD-318 US-303 (D3) — the add form's own rows: the grouped type picker
 * (hiding unused credential types from Add while keeping all 425 editable), a pointer to
 * Settings -> Models when model keys aren't read from this workspace, and Tools/Channels
 * pointers when someone searches for an app like Slack or Stripe.
 */
import { useMemo, useState } from 'react'
import Link from 'next/link'

import { SettingRow } from '@/components/settings/parts/setting-row'
import type { CredentialType } from '@/lib/api/credentials'

import {
  CHANNELS_LINK_LABEL,
  DESCRIPTION_LABEL,
  ENVIRONMENTS,
  ENVIRONMENT_LABEL,
  MODEL_KEYS_HINT,
  MODEL_KEYS_LINK_LABEL,
  NAME_LABEL,
  TAGS_HELP,
  TAGS_LABEL,
  TOOLS_LINK_LABEL,
  TYPE_FILTER_PLACEHOLDER,
  TYPE_LABEL,
  TYPE_PLACEHOLDER,
} from './copy'
import { SELECT_CLASS } from './credential-filters'
import { TextRow } from './field-row'
import type { useAddForm } from './use-add-form'

const WIDTH = 'w-[17rem] max-w-full'

const GROUP_ORDER: readonly string[] = [
  'connectors',
  'deploy_targets',
  'sandboxes',
  'issue_tracking',
  'databases',
  'telemetry',
  'ssh',
  'shops_and_social',
  'models',
  'mcp',
]

interface ElsewhereHint {
  readonly label: string
  readonly href: string
  readonly linkText: string
  readonly secondaryHref?: string
  readonly secondaryText?: string
}

const CHANNEL_TERMS: Readonly<Record<string, string>> = {
  telegram: 'Telegram',
  whatsapp: 'WhatsApp',
  discord: 'Discord',
  teams: 'Microsoft Teams',
}

const APP_TERMS: Readonly<Record<string, string>> = {
  stripe: 'Stripe',
  gmail: 'Gmail',
  hubspot: 'HubSpot',
  jira: 'Jira',
  notion: 'Notion',
  linear: 'Linear',
  salesforce: 'Salesforce',
  zendesk: 'Zendesk',
  asana: 'Asana',
  trello: 'Trello',
  dropbox: 'Dropbox',
  airtable: 'Airtable',
  figma: 'Figma',
  calendar: 'Google Calendar',
  drive: 'Google Drive',
}

/** Seeded model keys offered on install workspaces (hidden on non-install workspaces). */
const SEEDED_MODEL_TERMS: Readonly<Record<string, string>> = {
  openai: 'OpenAI',
  anthropic: 'Anthropic',
  claude: 'Anthropic',
  bedrock: 'AWS Bedrock',
  xai: 'xAI',
  grok: 'xAI',
  huggingface: 'Hugging Face',
}

/** Model providers without a seeded credential type — always managed in Settings -> Models. */
const ALWAYS_MODELS_PAGE_TERMS: Readonly<Record<string, string>> = {
  gemini: 'Google Gemini',
  openrouter: 'OpenRouter',
}

function matchesTerm(query: string, term: string, allowPrefix: boolean): boolean {
  const words = query.split(/[^a-z0-9]+/).filter(Boolean)
  if (words.includes(term)) return true
  return allowPrefix && query.length >= 3 && !query.includes(' ') && term.startsWith(query)
}

export function elsewhereHintFor(
  query: string,
  hasModelGroup: boolean,
  hasOfferedMatch = false,
): ElsewhereHint | null {
  const q = query.trim().toLowerCase()
  if (q.length < 2) return null
  if (hasOfferedMatch) return null
  const allowPrefix = true

  if (matchesTerm(q, 'slack', allowPrefix)) {
    return {
      label: 'Slack',
      href: '/tools',
      linkText: TOOLS_LINK_LABEL,
      secondaryHref: '/settings/channels',
      secondaryText: CHANNELS_LINK_LABEL,
    }
  }
  for (const [term, label] of Object.entries(CHANNEL_TERMS)) {
    if (matchesTerm(q, term, allowPrefix)) {
      return { label, href: '/settings/channels', linkText: CHANNELS_LINK_LABEL }
    }
  }
  for (const [term, label] of Object.entries(ALWAYS_MODELS_PAGE_TERMS)) {
    if (matchesTerm(q, term, allowPrefix)) {
      return { label, href: '/settings/models', linkText: MODEL_KEYS_LINK_LABEL }
    }
  }
  if (!hasModelGroup) {
    for (const [term, label] of Object.entries(SEEDED_MODEL_TERMS)) {
      if (matchesTerm(q, term, allowPrefix)) {
        return { label, href: '/settings/models', linkText: MODEL_KEYS_LINK_LABEL }
      }
    }
  }
  for (const [term, label] of Object.entries(APP_TERMS)) {
    if (matchesTerm(q, term, allowPrefix)) {
      return { label, href: '/tools', linkText: TOOLS_LINK_LABEL }
    }
  }
  return null
}

/** Keep only server-offered types when `offer_in_add` metadata is present. */
export function addableTypesOf(types: readonly CredentialType[]): readonly CredentialType[] {
  const hasAnnotations = types.some((t) => typeof t.offer_in_add === 'boolean')
  return hasAnnotations ? types.filter((t) => t.offer_in_add) : types
}

function typeLabel(type: CredentialType, duplicateNames: ReadonlySet<string>): string {
  return duplicateNames.has(type.display_name) ? `${type.display_name} (${type.name})` : type.display_name
}

interface GroupedTypes {
  readonly key: string
  readonly label: string
  readonly items: readonly CredentialType[]
}

function groupTypes(types: readonly CredentialType[]): readonly GroupedTypes[] {
  const buckets = new Map<string, { label: string; items: CredentialType[] }>()
  for (const t of types) {
    const key = t.use_group || 'other'
    const label = t.use_group_label || 'Other'
    const bucket = buckets.get(key)
    if (bucket) bucket.items.push(t)
    else buckets.set(key, { label, items: [t] })
  }
  const ordered: GroupedTypes[] = []
  for (const key of GROUP_ORDER) {
    const bucket = buckets.get(key)
    if (bucket && bucket.items.length > 0) {
      ordered.push({ key, label: bucket.label, items: bucket.items })
      buckets.delete(key)
    }
  }
  for (const [key, bucket] of Array.from(buckets.entries())) {
    if (bucket.items.length > 0) ordered.push({ key, label: bucket.label, items: bucket.items })
  }
  return ordered
}

function matchesType(t: CredentialType, q: string): boolean {
  return (
    t.display_name.toLowerCase().includes(q) ||
    t.name.toLowerCase().includes(q) ||
    (t.use_group_label ?? '').toLowerCase().includes(q) ||
    (t.category ?? '').toLowerCase().includes(q)
  )
}

function TypeSelectHints({
  typeFilter,
  hasMatch,
  elsewhere,
  showModelsHint,
}: {
  readonly typeFilter: string
  readonly hasMatch: boolean
  readonly elsewhere: ElsewhereHint | null
  readonly showModelsHint: boolean
}) {
  return (
    <>
      {elsewhere && (
        <p role="status" aria-live="polite" data-testid="credential-elsewhere-hint" className="m-0 text-[11px] text-muted-foreground">
          {elsewhere.label} connects on{' '}
          <Link href={elsewhere.href} className="underline hover:text-foreground">{elsewhere.linkText}</Link>
          {elsewhere.secondaryHref && elsewhere.secondaryText && (
            <>
              {' '}or{' '}
              <Link href={elsewhere.secondaryHref} className="underline hover:text-foreground">{elsewhere.secondaryText}</Link>
            </>
          )}
          , not here.
        </p>
      )}
      {typeFilter.trim() !== '' && !hasMatch && !elsewhere && (
        <p role="status" aria-live="polite" data-testid="credential-no-match-hint" className="m-0 text-[11px] text-muted-foreground">
          No credential types match &ldquo;{typeFilter.trim()}&rdquo;. Apps like Slack, Gmail, and Stripe connect on{' '}
          <Link href="/tools" className="underline hover:text-foreground">{TOOLS_LINK_LABEL}</Link>.
        </p>
      )}
      {showModelsHint && (
        <p data-testid="credential-models-hint" className="m-0 text-[11px] text-muted-foreground">
          {MODEL_KEYS_HINT}{' '}
          <Link href="/settings/models" className="underline hover:text-foreground">{MODEL_KEYS_LINK_LABEL}</Link>.
        </p>
      )}
    </>
  )
}

function TypeSelectControl({
  controlId,
  typeFilter,
  onFilterChange,
  typeId,
  onChooseType,
  grouped,
  filteredTypes,
  duplicateNames,
  hasMatch,
  elsewhere,
  showModelsHint,
}: {
  readonly controlId: string
  readonly typeFilter: string
  readonly onFilterChange: (next: string) => void
  readonly typeId: string
  readonly onChooseType: (id: string) => void
  readonly grouped: ReadonlyArray<{ readonly key: string; readonly label: string; readonly items: readonly CredentialType[] }> | null
  readonly filteredTypes: readonly CredentialType[]
  readonly duplicateNames: ReadonlySet<string>
  readonly hasMatch: boolean
  readonly elsewhere: ElsewhereHint | null
  readonly showModelsHint: boolean
}) {
  return (
    <div className={`flex flex-col gap-1.5 ${WIDTH}`}>
      <input
        type="search"
        aria-label="Filter credential types"
        value={typeFilter}
        onChange={(event) => onFilterChange(event.target.value)}
        placeholder={TYPE_FILTER_PLACEHOLDER}
        className="h-8 w-full rounded-md border border-input bg-background px-2.5 text-[12px] text-foreground placeholder:text-muted-foreground"
      />
      <select id={controlId} value={typeId} onChange={(event) => onChooseType(event.target.value)} className={`${SELECT_CLASS} w-full`}>
        <option value="" disabled>{TYPE_PLACEHOLDER}</option>
        {grouped
          ? grouped.map((group) => (
              <optgroup key={group.key} label={group.label}>
                {group.items.map((type) => (
                  <option key={type.id} value={String(type.id)}>{typeLabel(type, duplicateNames)}</option>
                ))}
              </optgroup>
            ))
          : filteredTypes.map((type) => (
              <option key={type.id} value={String(type.id)}>{typeLabel(type, duplicateNames)}</option>
            ))}
      </select>
      <TypeSelectHints typeFilter={typeFilter} hasMatch={hasMatch} elsewhere={elsewhere} showModelsHint={showModelsHint} />
    </div>
  )
}

export function AddMeta({ form, types }: { readonly form: ReturnType<typeof useAddForm>; readonly types: readonly CredentialType[] }) {
  const { values, set } = form
  const [typeFilter, setTypeFilter] = useState('')
  const offeredTypes = useMemo(() => addableTypesOf(types), [types])
  const hasServerGroups = useMemo(() => offeredTypes.some((t) => Boolean(t.use_group)), [offeredTypes])
  const hasModelGroup = useMemo(() => offeredTypes.some((t) => t.use_group === 'models'), [offeredTypes])

  const duplicateNames = useMemo(() => {
    const counts = new Map<string, number>()
    for (const t of offeredTypes) counts.set(t.display_name, (counts.get(t.display_name) ?? 0) + 1)
    return new Set(Array.from(counts.entries()).filter(([, c]) => c > 1).map(([name]) => name))
  }, [offeredTypes])

  const { filteredTypes, hasMatch } = useMemo(() => {
    const q = typeFilter.trim().toLowerCase()
    if (!q) return { filteredTypes: offeredTypes, hasMatch: true }
    const directMatches = offeredTypes.filter((t) => matchesType(t, q))
    const selected = values.typeId ? offeredTypes.find((t) => String(t.id) === values.typeId) : undefined
    const withSelected =
      selected && !directMatches.some((t) => t.id === selected.id) ? [selected, ...directMatches] : directMatches
    return { filteredTypes: withSelected, hasMatch: directMatches.length > 0 }
  }, [offeredTypes, typeFilter, values.typeId])

  const grouped = useMemo(() => (hasServerGroups ? groupTypes(filteredTypes) : null), [hasServerGroups, filteredTypes])
  const elsewhere = useMemo(
    () => elsewhereHintFor(typeFilter, hasModelGroup, hasMatch),
    [typeFilter, hasModelGroup, hasMatch],
  )

  return (
    <>
      <SettingRow
        label={`${TYPE_LABEL} *`} testId="credential-add-type"
        control={({ controlId }) => (
          <TypeSelectControl
            controlId={controlId}
            typeFilter={typeFilter}
            onFilterChange={setTypeFilter}
            typeId={values.typeId}
            onChooseType={form.chooseType}
            grouped={grouped}
            filteredTypes={filteredTypes}
            duplicateNames={duplicateNames}
            hasMatch={hasMatch}
            elsewhere={elsewhere}
            showModelsHint={hasServerGroups && !hasModelGroup}
          />
        )}
      />
      <TextRow label={`${NAME_LABEL} *`} value={values.name} onChange={(name) => set({ name })} readOnly={false} testId="credential-add-name" />
      <SettingRow
        label={ENVIRONMENT_LABEL} testId="credential-add-environment"
        control={({ controlId }) => (
          <select id={controlId} value={values.environment} onChange={(event) => set({ environment: event.target.value })} className={`${SELECT_CLASS} ${WIDTH}`}>
            {ENVIRONMENTS.map((env) => <option key={env.value} value={env.value}>{env.label}</option>)}
          </select>
        )}
      />
      <TextRow label={DESCRIPTION_LABEL} value={values.description} onChange={(description) => set({ description })} readOnly={false} testId="credential-add-description" />
      <TextRow label={TAGS_LABEL} help={TAGS_HELP} value={values.tags} onChange={(tags) => set({ tags })} readOnly={false} testId="credential-add-tags" />
    </>
  )
}
