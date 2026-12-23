'use client'

/**
 * PRD-315 4.12: under the search, the two tools that had tabs of their own, each a card that opens. Which are open is
 * kept in this browser.
 */
import { useState, type ReactNode } from 'react'

import { RAGContextBuilder } from '@/components/context/rag-context-builder'
import { MultimodalKnowledgePanel } from '@/components/knowledge/MultimodalKnowledgePanel'
import { SettingsCard } from '@/components/shared/fold/settings-card'
import { useCardState } from '@/components/shared/fold/use-card-state'

const EXTRACTED = 'extracted'
const ADVANCED = 'advanced'
const CARDS: readonly string[] = [EXTRACTED, ADVANCED]
/** The name their state is kept under. */
const KEPT_AS = 'knowledge.search'

/** Draws its tool from the first time it is opened, and keeps it: a closed card reads nothing until then. */
function FromFirstOpening({ open, children }: { readonly open: boolean; readonly children: ReactNode }) {
  const [opened, setOpened] = useState(open)
  if (open && !opened) setOpened(true)
  return opened ? <div className="min-w-0 pt-2">{children}</div> : null
}

export function SearchTools() {
  const cards = useCardState(CARDS, 'closed', KEPT_AS)
  return (
    <div className="space-y-3">
      <SettingsCard
        title="Tables, images and formulas"
        summary="Look through what was taken out of your documents besides their text."
        description="What was taken out of your documents besides their text."
        testId="knowledge-extracted"
        {...cards.bind(EXTRACTED)}
      >
        <FromFirstOpening open={cards.isOpen(EXTRACTED)}><MultimodalKnowledgePanel /></FromFirstOpening>
      </SettingsCard>
      <SettingsCard
        title="Advanced"
        summary="Test what an agent is given for a question."
        description="Ask a question and see the passages an agent would be given, with the limits you set."
        testId="knowledge-search-advanced"
        {...cards.bind(ADVANCED)}
      >
        <FromFirstOpening open={cards.isOpen(ADVANCED)}><RAGContextBuilder /></FromFirstOpening>
      </SettingsCard>
    </div>
  )
}
