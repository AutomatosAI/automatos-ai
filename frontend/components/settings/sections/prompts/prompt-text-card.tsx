'use client'

/**
 * PRD-294 §4.8 (US-206) — the opened prompt's text in a large monospaced field, an optional change note, the names
 * the code fills in as chips under it, and the actions. A reader sees the text as it is, with no field and no
 * action.
 */
import { useId, type ReactNode } from 'react'

import { Input } from '@/components/ui/input'
import { Textarea } from '@/components/ui/textarea'
import { SettingsCard } from '@/components/shared/fold/settings-card'
import type { PromptVersion } from '@/lib/api/system-prompts'

import { NOTE_LABEL, NO_VERSION_YET_LINE, STATE_WORDS, TEXT_LABEL, editingFrom, liveSince } from './copy'
import { PlaceholderChips } from './placeholder-chips'
import { NOTE_MAX_CHARS } from './prompt-model'
import type { PromptText } from './use-prompt-text'

const FIELD_CLASS = 'min-h-[320px] font-mono text-[13px] leading-relaxed'

export interface PromptTextCardProps {
  /** null: the names are not said. */
  readonly names: readonly string[] | null
  /** The version the text on screen starts from: the newest draft, else the live one. */
  readonly from: PromptVersion | undefined
  /** The number of the version in use, when it went live after `from`, a draft, was saved. */
  readonly newerLive?: number
  /** No version is kept yet: the text is the words in use (a workspace's own prompt nobody has changed since). */
  readonly noVersionYet?: boolean
  readonly text: PromptText
  readonly readOnly: boolean
  /** The actions row, drawn under the chips for a person who may change the prompt. */
  readonly actions: ReactNode
}

function lineOf({ from, newerLive, noVersionYet }: Pick<PromptTextCardProps, 'from' | 'newerLive' | 'noVersionYet'>): string | undefined {
  if (!from) return noVersionYet ? NO_VERSION_YET_LINE : undefined
  const line = editingFrom(from.version_number, STATE_WORDS[from.status])
  return newerLive === undefined ? line : `${line} ${liveSince(newerLive)}`
}

export function PromptTextCard({ names, from, newerLive, noVersionYet = false, text, readOnly, actions }: PromptTextCardProps) {
  const fieldId = useId()
  const noteId = useId()
  return (
    <SettingsCard alwaysOpen title={TEXT_LABEL} description={lineOf({ from, newerLive, noVersionYet })} unsaved={text.dirty} testId="prompt-text-card">
      <div className="flex flex-col gap-4 py-3">
        {readOnly ? (
          <pre className="m-0 whitespace-pre-wrap rounded-lg border border-border bg-secondary/40 p-4 font-mono text-[13px] leading-relaxed text-foreground" data-testid="prompt-text-read">
            {text.content}
          </pre>
        ) : (
          <>
            <label htmlFor={fieldId} className="sr-only">{TEXT_LABEL}</label>
            <Textarea id={fieldId} value={text.content} onChange={(event) => text.setContent(event.target.value)} className={FIELD_CLASS} spellCheck={false} />
            <div className="flex flex-col gap-1.5">
              <label htmlFor={noteId} className="text-[12.5px] font-medium text-muted-foreground">{NOTE_LABEL}</label>
              <Input id={noteId} value={text.note} maxLength={NOTE_MAX_CHARS} onChange={(event) => text.setNote(event.target.value)} />
            </div>
          </>
        )}
        <PlaceholderChips names={names} refused={text.refused} />
        {!readOnly && actions}
      </div>
    </SettingsCard>
  )
}
