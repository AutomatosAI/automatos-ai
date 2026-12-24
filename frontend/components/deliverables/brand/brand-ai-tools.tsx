'use client'

/**
 * PRD-251B US-B304 — the Brand kit tab's AI tools: each media toolkit the capability
 * registry can offer (connected, to connect in Composio, unavailable and why), Templates
 * and Kokoro built in and free; the default per media type, from what is offered now; the
 * monthly media cap and the per-post cap, with this month's spend. Paid tools are connected
 * in Composio only (D15). Owners and admins change them; the server checks every choice.
 * F252: a dropdown with one choice says why, and what to connect for more.
 * PRD-315 6.7: a card that opens and closes. They are not part of the kit, so they keep their
 * own Save, and the card says so.
 */
import { Loader2 } from 'lucide-react'

import { SettingsCard } from '@/components/shared/fold/settings-card'
import type { CardOpening } from '@/components/shared/fold/use-card-state'
import { Button } from '@/components/ui/button'
import { Input } from '@/components/ui/input'
import { Label } from '@/components/ui/label'
import type { SocialMediaToolkitRow, SocialMediaToolsResponse, SocialMediaType } from '@/lib/brand-style-types'
import { useSocialMediaTools } from '@/hooks/use-media-tools'
import { useSocialsOn } from '@/hooks/use-socials-api'
import { ConnectToolkit } from '../socials/connect-toolkit'
import { oneChoiceHint } from './brand-ai-tools-model'
import { useAiToolsDraft, type AiToolsDraft } from './use-ai-tools-draft'

export const MEDIA_TYPE_LABELS: Record<SocialMediaType, string> = {
  images: 'Images',
  ai_images: 'AI images',
  footage: 'Footage',
  voice: 'Voice',
}
const MEDIA_TYPES = Object.keys(MEDIA_TYPE_LABELS) as SocialMediaType[]
const SELECT_CLASS = 'h-9 w-full rounded-md border border-input bg-background px-2 text-sm'
export const SOCIALS_OFF_NOTE = 'AI tools are part of Socials: turn Socials on in the Socials tab to choose them.'
const AI_TOOLS = 'AI tools'
const SAVE_AI_TOOLS = 'Save AI tools'
const TOOLS_FAILED = 'The AI tools could not be loaded.'

function usd(value: number): string {
  return `$${value.toFixed(2)}`
}

function ToolkitState({ row, canEdit }: { row: SocialMediaToolkitRow; canEdit: boolean }) {
  if (row.status === 'connect') {
    return canEdit ? <ConnectToolkit toolkit={row.toolkit} label={row.label} purpose={`${row.label} here`} /> : <span>Not connected</span>
  }
  if (row.status === 'unavailable') return <span>Unavailable: {row.reason}</span>
  return <span>{row.status === 'builtin' ? 'Built in · free' : 'Connected'}</span>
}

function ToolkitRows({ rows, canEdit }: { rows: SocialMediaToolkitRow[]; canEdit: boolean }) {
  return (
    <ul aria-label="Media toolkits" className="divide-y rounded-lg border">
      {rows.map((row) => (
        <li key={`${row.kind}-${row.toolkit}`} className="flex flex-wrap items-center justify-between gap-2 px-3 py-2 text-sm">
          <span className="font-medium text-foreground">{row.label} <span className="text-xs font-normal text-muted-foreground">· {row.kind}</span></span>
          <span className="text-xs text-muted-foreground"><ToolkitState row={row} canEdit={canEdit} /></span>
        </li>
      ))}
    </ul>
  )
}

interface ToolsFormProps {
  tools: SocialMediaToolsResponse
  draft: AiToolsDraft
  canEdit: boolean
}

/** The default tool of one media type, from what is offered now. */
function DefaultTool({ type, tools, draft }: Omit<ToolsFormProps, 'canEdit'> & { type: SocialMediaType }) {
  const hint = oneChoiceHint(type, tools)
  const offered = tools.offered[type] ?? []
  const value = draft.defaults[type]
  return (
    <div>
      <Label htmlFor={`media-default-${type}`} className="text-xs">{MEDIA_TYPE_LABELS[type]}</Label>
      <select
        id={`media-default-${type}`} className={SELECT_CLASS} value={value} aria-describedby={hint ? `media-default-${type}-hint` : undefined}
        onChange={(e) => draft.setDefault(type, e.target.value)}
      >
        {!offered.some((choice) => choice.value === value) && <option value={value}>{value} (not available now)</option>}
        {offered.map((choice) => <option key={choice.value} value={choice.value}>{choice.label}</option>)}
      </select>
      {hint && <p id={`media-default-${type}-hint`} className="mt-1 text-xs text-muted-foreground">{hint}</p>}
    </div>
  )
}

function ToolsForm({ tools, draft, canEdit }: ToolsFormProps) {
  return (
    <fieldset disabled={!canEdit} className="grid gap-3 sm:grid-cols-2">
      {MEDIA_TYPES.map((type) => <DefaultTool key={type} type={type} tools={tools} draft={draft} />)}
      <div>
        <Label htmlFor="media-cap-monthly" className="text-xs">Monthly media cap (USD)</Label>
        <Input id="media-cap-monthly" type="number" min={0} step="0.01" value={draft.monthly} onChange={(e) => draft.setMonthly(e.target.value)} />
      </div>
      <div>
        <Label htmlFor="media-cap-post" className="text-xs">Per-post media cap (USD)</Label>
        <Input id="media-cap-post" type="number" min={0} step="0.01" value={draft.perPost} onChange={(e) => draft.setPerPost(e.target.value)} />
      </div>
      <p className="text-xs text-muted-foreground sm:col-span-2">
        Spent this month: {usd(tools.spend.month_usd)} of {usd(tools.caps.monthly_usd)}, until {new Date(tools.spend.period_end).toLocaleDateString()}.
        {tools.caps.problem ? ` ${tools.caps.problem}` : ''}
      </p>
      {canEdit && (
        <div className="sm:col-span-2">
          <Button type="button" onClick={draft.save} disabled={draft.saving || !draft.capsValid}>
            {draft.saving ? 'Saving…' : SAVE_AI_TOOLS}
          </Button>
        </div>
      )}
    </fieldset>
  )
}

/** The closed card's line: the tools connected and what they cost so far, or why there are none. */
function summaryOf(socialsOn: boolean, tools: ReturnType<typeof useSocialMediaTools>): string {
  if (!socialsOn) return SOCIALS_OFF_NOTE
  if (tools.isError) return TOOLS_FAILED
  if (!tools.data) return 'Loading…'
  const { toolkits, spend, caps } = tools.data
  const connected = toolkits.filter((row) => row.status === 'available').length
  return `${connected} connected · ${usd(spend.month_usd)} of ${usd(caps.monthly_usd)} spent this month`
}

export function BrandAiTools({ canEdit, opening }: { canEdit: boolean; opening: CardOpening }) {
  const { socialsOn } = useSocialsOn()
  const tools = useSocialMediaTools()
  const draft = useAiToolsDraft(tools.data)
  return (
    <SettingsCard
      testId="brand-card-tools" title={AI_TOOLS} summary={summaryOf(socialsOn, tools)} unsaved={draft?.unsaved} {...opening}
      description={`Templates and Kokoro are free and built in. Paid tools use your own account, connected on Tools & Integrations. This card is saved on its own, with ${SAVE_AI_TOOLS}.`}
    >
      <section aria-label={AI_TOOLS} className="flex flex-col gap-3">
        {!socialsOn && <p className="text-sm text-muted-foreground">{SOCIALS_OFF_NOTE}</p>}
        {socialsOn && tools.isLoading && (
          <p className="flex items-center gap-2 text-sm text-muted-foreground"><Loader2 className="h-4 w-4 animate-spin" aria-hidden /> Loading the AI tools…</p>
        )}
        {socialsOn && tools.isError && <p className="text-sm text-destructive">{TOOLS_FAILED}</p>}
        {tools.data && draft && (
          <>
            <ToolkitRows rows={tools.data.toolkits} canEdit={canEdit} />
            <ToolsForm tools={tools.data} draft={draft} canEdit={canEdit} />
          </>
        )}
      </section>
    </SettingsCard>
  )
}
