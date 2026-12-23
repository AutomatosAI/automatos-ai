'use client'

/**
 * PRD-293 US-410 — the list of blocked actions, one card, one part of the section's draft. The editor holds one
 * action slug per line and counts them as they are typed; a change marks the card "Unsaved" and names it on the
 * Save bar. Save writes the JSON list the server reads; a line that is not an action slug refuses the save and
 * says which; an empty list asks for a second confirmation first; a refused save keeps the text. An unreadable
 * stored value is shown as stored, with the warning that every action is refused until it is saved again.
 * Read-only, the card lists the slugs as text. While the list is read again the editor takes no typing; when that
 * read failed the card says so, with Retry, and Save is refused until the list has been read.
 */
import { useState } from 'react'

import { StateChip } from '@/components/settings/parts/chips'
import { SettingRow } from '@/components/settings/parts/setting-row'
import { SettingsCard } from '@/components/settings/parts/settings-card'
import { settingAnchor } from '@/components/settings/shell/settings-register'
import { DeleteConfirmation } from '@/components/shared/delete-confirmation'
import { DraftRefusal } from '@/components/shared/page/draft/draft-model'
import { useDraftPart } from '@/components/shared/page/draft/draft-registry'
import { Button } from '@/components/ui/button'
import { OUTLINE_BUTTON } from '@/components/settings/parts/chips'
import { Textarea } from '@/components/ui/textarea'
import {
  EMPTY_CONFIRM, EMPTY_NOT_CONFIRMED, EMPTY_TITLE, EMPTY_WARNING, LIST_HELP, LIST_LABEL, LIST_LINE, LIST_PART_LABEL,
  LIST_TITLE, NOTHING_BLOCKED, REREAD_FAILED, REREAD_FIRST, REREAD_RETRY, UNREADABLE_STORED, actionsCount, notSlugsLine,
} from './copy'
import {
  COMPOSIO_CATEGORY, COMPOSIO_DENIED_ACTIONS_KEY, denyListEditorText, normalizeDeniedActions, notActionSlugs, parseDeniedActions,
} from './deny-list'
import { useConfirmEmpty } from './use-confirm-empty'
import type { ListReread } from './use-blocked-actions-read'

export const BLOCKED_LIST_AREA = 'blocked-list'
const LIST_PART_ID = 'blocked-list'
const EDITOR_ROWS = 10
/** What "Search settings" links to. */
const LIST_ANCHOR = settingAnchor(COMPOSIO_CATEGORY, COMPOSIO_DENIED_ACTIONS_KEY)

function UnreadableWarning() {
  return (
    <p role="alert" className="m-0 mt-3 rounded-lg border border-destructive/40 bg-destructive/10 px-3 py-2 text-[13px] text-destructive">
      {UNREADABLE_STORED}
    </p>
  )
}

/** The list could not be read again: what is shown may not be in force; Retry reads it again. */
function RereadFailed({ reread }: { readonly reread: ListReread }) {
  if (!reread.failed) return null
  return (
    <div role="alert" data-testid="blocked-reread-failed"
      className="mt-3 flex flex-wrap items-center gap-3 rounded-lg border border-destructive/40 bg-destructive/10 px-3 py-2">
      <p className="m-0 flex-1 text-[13px] text-destructive">{REREAD_FAILED}</p>
      <Button type="button" variant="outline" className={OUTLINE_BUTTON} onClick={reread.retry}>{REREAD_RETRY}</Button>
    </div>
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
  /** Whether the list shown is the one stored, or its re-read failed. */
  readonly reread: ListReread
  /** Stores the list's JSON text; rejects when the server refused it. */
  readonly onSave: (value: string) => Promise<void>
}

function ReadOnlyCard({ stored, reread }: Pick<DenyListCardProps, 'stored' | 'reread'>) {
  const slugs = parseDeniedActions(stored)
  return (
    <SettingsCard alwaysOpen title={LIST_TITLE} description={LIST_LINE} testId="blocked-list-card">
      <RereadFailed reread={reread} />
      {slugs === null && <UnreadableWarning />}
      <SettingRow id={LIST_ANCHOR} label={LIST_LABEL} readOnly value={slugs === null ? null : actionsCount(slugs.length)}>
        <SlugList raw={stored} />
      </SettingRow>
    </SettingsCard>
  )
}

/** The editor: its text is the person's edit, or the stored list when they have not changed it. */
function EditorCard({ stored, setHere, reread, onSave }: Omit<DenyListCardProps, 'readOnly'>) {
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
      if (!reread.current) throw new DraftRefusal(REREAD_FIRST)
      if (invalid.length > 0) throw new DraftRefusal(notSlugsLine(invalid))
      if (slugs.length === 0 && !(await confirmEmpty.ask())) throw new DraftRefusal(EMPTY_NOT_CONFIRMED)
      const sent = edit
      await onSave(JSON.stringify(slugs))
      setEdit((now) => (now === sent ? null : now))
    },
    discard: () => setEdit(null),
  })
  return (
    <SettingsCard alwaysOpen title={LIST_TITLE} description={LIST_LINE} unsaved={dirty} testId="blocked-list-card">
      <RereadFailed reread={reread} />
      {parseDeniedActions(stored) === null && <UnreadableWarning />}
      <SettingRow
        id={LIST_ANCHOR} label={LIST_LABEL} help={LIST_HELP}
        marks={<StateChip tone="resting" testId="blocked-count">{actionsCount(slugs.length)}</StateChip>}
      >
        <Textarea
          aria-label={LIST_LABEL} value={text} rows={EDITOR_ROWS} spellCheck={false} className="font-mono text-xs"
          readOnly={!reread.current}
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

export function DenyListCard({ stored, setHere, readOnly, reread, onSave }: DenyListCardProps) {
  if (readOnly) return <ReadOnlyCard stored={stored} reread={reread} />
  return <EditorCard stored={stored} setHere={setHere} reread={reread} onSave={onSave} />
}
