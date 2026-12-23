'use client'

/**
 * PRD-293 §4.5, US-208 — the mark beside a section's name in the list when something it holds cannot work: a
 * small destructive dot and the server's short word ("No key"). The server's sentence is the mark's title for a
 * pointer, and the row's description for a screen reader (the row points at it with `aria-describedby`).
 */
import type { SettingsAttention } from '@/lib/settings/overview'

export interface AttentionMarkProps {
  readonly mark: SettingsAttention
  /** The id the row's `aria-describedby` names; the sentence is drawn under it, hidden from sight. */
  readonly descriptionId: string
}

export function AttentionMark({ mark, descriptionId }: AttentionMarkProps) {
  return (
    <span
      title={mark.detail || undefined}
      data-testid="settings-attention"
      className="inline-flex shrink-0 items-center gap-[5px] whitespace-nowrap text-[11.5px] font-medium text-foreground"
    >
      <span aria-hidden="true" className="h-1.5 w-1.5 shrink-0 rounded-full bg-destructive" />
      <span>{mark.word}</span>
      {mark.detail && <span id={descriptionId} hidden>{mark.detail}</span>}
    </span>
  )
}
