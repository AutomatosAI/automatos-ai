'use client'

/**
 * PRD-291 §4.4 — the Runtime choice (an API model, or a session on the person's machine) and the note
 * "What the choice changes" beside it. Drawn by the Model tab only while the server says session mode is
 * on (D19). A pick goes to the page's settings form (`setRuntimeField('runtime', …)`); Save sends it.
 * A viewer reads the runtime as text.
 *
 * The note is today's, moved from the Runtime section. Night 1 (2026-09-18): every piece of work the
 * owner graded 5/5 came from a session agent and none from an API agent, because API agents cannot read
 * the owner's files or other tickets, and nothing on the form said so.
 *
 * §4.9a: laid out from the width it is given, never the window's. The two options are tiles that sit side by
 * side when there is room for both and stack in a narrow column; the note keeps to a readable measure.
 */
import { TerminalSquare } from 'lucide-react'

import type { RuntimeKind } from '@/components/agents/runtime-section'
import { cn } from '@/lib/utils'
import {
  NOTE_API_TERM, NOTE_API_TEXT, NOTE_SESSION_TERM, NOTE_SESSION_TEXT, NOTE_TITLE, RUNTIME_API_HINT, RUNTIME_API_LABEL,
  RUNTIME_LABEL, RUNTIME_SESSION_HINT, RUNTIME_SESSION_LABEL,
} from './model-copy'
import { READABLE_CLASS, TabPair } from '@/components/shared/page/columns'
import { ReadOnlyValue } from '@/components/shared/page/page-parts'

const RUNTIME_OPTIONS: readonly { id: RuntimeKind; label: string; hint: string }[] = [
  { id: 'api', label: RUNTIME_API_LABEL, hint: RUNTIME_API_HINT },
  { id: 'cli', label: RUNTIME_SESSION_LABEL, hint: RUNTIME_SESSION_HINT },
]

/** The runtime's name as the tab writes it. */
export function runtimeLabel(runtime: RuntimeKind): string {
  return runtime === 'cli' ? RUNTIME_SESSION_LABEL : RUNTIME_API_LABEL
}

function RuntimeNote() {
  return (
    <div className={`rounded-md border border-border/40 bg-muted/30 p-3 text-xs ${READABLE_CLASS}`} data-testid="runtime-explainer">
      <p className="mb-2 font-medium text-foreground">{NOTE_TITLE}</p>
      <dl className="space-y-2 text-muted-foreground">
        <div>
          <dt className="inline font-medium text-foreground">{NOTE_API_TERM}: </dt>
          <dd className="inline">{NOTE_API_TEXT}</dd>
        </div>
        <div>
          <dt className="inline font-medium text-foreground">{NOTE_SESSION_TERM}: </dt>
          <dd className="inline">{NOTE_SESSION_TEXT}</dd>
        </div>
      </dl>
    </div>
  )
}

interface RuntimeOptionsProps {
  readonly value: RuntimeKind
  readonly onChange: (runtime: RuntimeKind) => void
}

interface RuntimeOptionProps {
  readonly option: (typeof RUNTIME_OPTIONS)[number]
  readonly checked: boolean
  readonly onChange: (runtime: RuntimeKind) => void
}

function RuntimeOption({ option, checked, onChange }: RuntimeOptionProps) {
  return (
    <label
      className={cn(
        'flex min-w-0 cursor-pointer items-start gap-3 rounded-md border p-4',
        checked ? 'border-foreground bg-card' : 'border-border',
      )}
    >
      <input
        type="radio"
        name="agent-runtime"
        className="mt-1"
        value={option.id}
        checked={checked}
        onChange={() => onChange(option.id)}
      />
      <span className="min-w-0 space-y-1">
        <span className="block text-sm font-medium text-foreground">{option.label}</span>
        <span className="block text-xs text-muted-foreground">{option.hint}</span>
      </span>
    </label>
  )
}

/** The two options as tiles: side by side when the width given holds two, one above the other when not. */
function RuntimeOptions({ value, onChange }: RuntimeOptionsProps) {
  return (
    <div role="radiogroup" aria-label={RUNTIME_LABEL}>
      <TabPair of="field" testId="runtime-options">
        {RUNTIME_OPTIONS.map((option) => (
          <RuntimeOption key={option.id} option={option} checked={value === option.id} onChange={onChange} />
        ))}
      </TabPair>
    </div>
  )
}

export interface RuntimeChoiceProps extends RuntimeOptionsProps {
  readonly canEdit: boolean
}

export function RuntimeChoice({ value, onChange, canEdit }: RuntimeChoiceProps) {
  return (
    <section className="space-y-3" data-testid="runtime-section">
      <div className="flex items-center gap-2">
        <TerminalSquare className="h-4 w-4 text-[hsl(var(--agent))]" aria-hidden />
        <h3 className="text-sm font-medium text-foreground">{RUNTIME_LABEL}</h3>
      </div>
      {canEdit ? (
        <RuntimeOptions value={value} onChange={onChange} />
      ) : (
        <ReadOnlyValue label={RUNTIME_LABEL} value={runtimeLabel(value)} testId="runtime-read-only" />
      )}
      <RuntimeNote />
    </section>
  )
}
