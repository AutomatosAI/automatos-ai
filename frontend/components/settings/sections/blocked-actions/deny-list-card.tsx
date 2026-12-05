'use client'

/**
 * PRD-293 US-410 — the list of blocked actions, one card, one part of the section's draft. The editor holds one
 * action slug per line and counts them as they are typed; a change marks the card "Unsaved" and names it on the
 * Save bar. Save writes the JSON list the server reads; a line that is not an action slug refuses the save and
 * says which; an empty list asks for a second confirmation first; a refused save keeps the text. An unreadable
 * stored value is shown as stored, with the warning that every action is refused until it is saved again.
 * Read-only, the card lists the slugs as text.
 */
import { useState } from 'react'

import { StateChip } from '@/components/settings/parts/chips'
import { SettingRow } from '@/components/settings/parts/setting-row'
import { SettingsCard } from '@/components/settings/parts/settings-card'
import { DeleteConfirmation } from '@/components/shared/delete-confirmation'
import { DraftRefusal } from '@/components/shared/page/draft/draft-model'
import { useDraftPart } from '@/components/shared/page/draft/draft-registry'
import { Textarea } from '@/components/ui/textarea'
import {
  EMPTY_CONFIRM, EMPTY_NOT_CONFIRMED, EMPTY_TITLE, EMPTY_WARNING, LIST_HELP, LIST_LABEL, LIST_LINE, LIST_PART_LABEL,
  LIST_TITLE, NOTHING_BLOCKED, UNREADABLE_STORED, actionsCount, notSlugsLine,
} from './copy'
import { denyListEditorText, normalizeDeniedActions, notActionSlugs, parseDeniedActions } from './deny-list'
import { useConfirmEmpty } from './use-confirm-empty'

export const BLOCKED_LIST_AREA = 'blocked-list'
const LIST_PART_ID = 'blocked-list'
const EDITOR_ROWS = 10

function UnreadableWarning() {
  return (
    <p role="alert" className="m-0 mt-3 rounded-lg border border-destructive/40 bg-destructive/10 px-3 py-2 text-[13px] text-destructive">
      {UNREADABLE_STORED}
    </p>
  )
}

function SlugList({ raw }: { readonly raw: string | null }) {
  const slugs = parseDeniedActions(raw)
  if (slugs === null) return <pre className="m-0 whitespace-pre-wrap font-mono text-xs text-foreground">{raw}</pre>
  if (slugs.length === 0) return <p className="m-0 text-[13px] text-muted-foreground">{NOTHING_BLOCKED}</p>
  return (
    <ul data-testid="blocked-list-read" className="m-0 flex list-none flex-col gap-1 p-0 font-mono text-xs text-foreground">
      {slugs.map((slug) => <li key={slug}>{slug}</li>)}
    </ul>
  )
}

interface DenyListCardProps {
  /** The stored value as read: a JSON list, an unreadable value, or nothing. */
  readonly stored: string | null
  readonly readOnly: boolean
  /** The list is set here; else it is the built-in list or the environment's, and any edit, even back to the
   * same list, is a change that makes it "Set here". */
  readonly setHere: boolean
  /** Stores the list's JSON text; rejects when the server refused it. */
  readonly onSave: (value: string) => Promise<void>
}

function ReadOnlyCard({ stored }: { readonly stored: string | null }) {
  const slugs = parseDeniedActions(stored)
  return (
    <SettingsCard alwaysOpen title={LIST_TITLE} description={LIST_LINE} testId="blocked-list-card">
      {slugs === null && <UnreadableWarning />}
      <SettingRow label={LIST_LABEL} readOnly value={slugs === null ? null : actionsCount(slugs.length)}>
        <SlugList raw={stored} />
      </SettingRow>
    </SettingsCard>
  )
}

/** The editor: its text is the person's edit, or the stored list when they have not changed it. */
function EditorCard({ stored, setHere, onSave }: Omit<DenyListCardProps, 'readOnly'>) {
  const start = denyListEditorText(stored)
  const [edit, setEdit] = useState<string | null>(null)
  const confirmEmpty = useConfirmEmpty()
  const text = edit ?? start
  const slugs = normalizeDeniedActions(text)
  const invalid = notActionSlugs(slugs)
  const dirty = edit !== null && (edit !== start || !setHere)
  useDraftPart({
    id: LIST_PART_ID, area: BLOCKED_LIST_AREA, label: LIST_PART_LABEL, dirty,
    save: async () => {
      if (invalid.length > 0) throw new DraftRefusal(notSlugsLine(invalid))
      if (slugs.length === 0 && !(await confirmEmpty.ask())) throw new DraftRefusal(EMPTY_NOT_CONFIRMED)
      await onSave(JSON.stringify(slugs))
      setEdit(null)
    },
    discard: () => setEdit(null),
  })
  return (
    <SettingsCard alwaysOpen title={LIST_TITLE} description={LIST_LINE} unsaved={dirty} testId="blocked-list-card">
      {parseDeniedActions(stored) === null && <UnreadableWarning />}
      <SettingRow label={LIST_LABEL} help={LIST_HELP} marks={<StateChip tone="resting" testId="blocked-count">{actionsCount(slugs.length)}</StateChip>}>
        <Textarea
          aria-label={LIST_LABEL} value={text} rows={EDITOR_ROWS} spellCheck={false} className="font-mono text-xs"
          aria-invalid={invalid.length > 0} onChange={(event) => setEdit(event.target.value)}
        />
        {invalid.length > 0 && <p className="m-0 text-xs text-destructive">{notSlugsLine(invalid)}</p>}
      </SettingRow>
      <DeleteConfirmation
        open={confirmEmpty.open} onOpenChange={(next) => { if (!next) confirmEmpty.settle(false) }}
        title={EMPTY_TITLE} description={EMPTY_WARNING} confirmLabel={EMPTY_CONFIRM}
        onConfirm={() => confirmEmpty.settle(true)}
      />
    </SettingsCard>
  )
}

export function DenyListCard({ stored, setHere, readOnly, onSave }: DenyListCardProps) {
  if (readOnly) return <ReadOnlyCard stored={stored} />
  return <EditorCard stored={stored} setHere={setHere} onSave={onSave} />
}
