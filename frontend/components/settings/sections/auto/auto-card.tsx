'use client'

/**
 * PRD-293 US-404 — one card of Auto's form: it opens and closes (every card, a reader's too, so it can be read),
 * says "Changed" when it holds a stored value that is not the default, says "Unsaved" when the section's draft
 * holds an edit in it, and shows a line built from its current values while closed.
 */
import type { ReactNode } from 'react'

import { SettingsCard } from '@/components/settings/parts/settings-card'
import type { CardOpening } from '@/components/settings/parts/use-card-state'
import { useDraft } from '@/components/shared/page/draft/draft-registry'
import { useAutoForm } from './auto-form-context'
import { cardChanged } from './auto-values'
import { cardWords } from './copy'
import type { AutoCardId } from './copy'

export interface AutoCardProps {
  readonly id: AutoCardId
  readonly opening: CardOpening
  readonly summary: ReactNode
  readonly children: ReactNode
}

export function AutoCard({ id, opening, summary, children }: AutoCardProps) {
  const { read } = useAutoForm()
  const { dirtyAreas } = useDraft()
  const { title, description } = cardWords(id)
  return (
    <SettingsCard
      title={title} description={description} summary={summary} changed={cardChanged(read, id)}
      unsaved={dirtyAreas.includes(id)} testId={`auto-card-${id}`} {...opening}
    >
      {children}
    </SettingsCard>
  )
}
