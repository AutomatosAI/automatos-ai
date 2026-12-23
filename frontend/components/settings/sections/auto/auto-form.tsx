'use client'

/**
 * PRD-293 US-404 — Auto's main column: Open all and Close all over the cards (§4.5): what Auto depends on, which
 * starts open only while something needs a person (PRD-315 1.9), then Model, Thinking, Personality, Acting on its
 * own, Heartbeat and Weekly review, which start closed. Each card comes back as it was left (PRD-315 1.10).
 *
 * Auto's settings are one part of the section's draft, across the cards that hold an edit: Save sends only the
 * changed fields in one request (`payloadOf`), a refused save keeps the edits and the bar says why, and Discard
 * puts every row back. The limits on acting on its own are a second part (their own route).
 */
import { useMemo, useState } from 'react'

import { OpenCloseAll } from '@/components/shared/fold/settings-card'
import { useCardState } from '@/components/shared/fold/use-card-state'
import { editsSinceSave } from '@/components/settings/parts/edits-since-save'
import { useDraftPart } from '@/components/shared/page/draft/draft-registry'
import { WhatAutoDependsOn, autoCardStart, useWhatAutoDependsOn } from '@/components/settings/what-auto-depends-on'
import type { AutoSettingPath } from '@/lib/settings/auto-settings'
import { ActingCard } from './acting-card'
import { AutoFormProvider } from './auto-form-context'
import type { AutoForm } from './auto-form-context'
import {
  NO_EDITS, editedCards, payloadOf, resetGroup, shownValue, withDashboardsModel, withEdit, withModel, withoutPaths,
} from './auto-values'
import type { AutoEdits, AutoRead } from './auto-values'
import { AUTO_CARDS, AUTO_PART_LABEL } from './copy'
import { HeartbeatCard } from './heartbeat-card'
import { ModelCard } from './model-card'
import { PersonalityCard } from './personality-card'
import { ThinkingCard } from './thinking-card'
import { useThinkingSupport } from './use-thinking-support'
import { WeeklyReviewCard } from './weekly-review-card'

const AUTO_PART_ID = 'auto-settings'
const CARD_IDS: readonly string[] = AUTO_CARDS.map((card) => card.id)
/** Where the open cards are kept in this browser. */
const KEPT_AS = 'settings.auto'

export interface AutoMainProps {
  readonly read: AutoRead
  readonly readOnly: boolean
  /** Saves these fields; rejects when refused. */
  readonly onSave: (body: Readonly<Record<string, unknown>>) => Promise<void>
  /** Takes one setting back to its default; rejects when refused. */
  readonly onReset: (path: AutoSettingPath) => Promise<void>
}

function useAutoDraft({ read, readOnly, onSave, onReset }: AutoMainProps) {
  const [edits, setEdits] = useState<AutoEdits>(NO_EDITS)
  const thinking = useThinkingSupport({
    provider: String(shownValue(read, edits, 'llm.provider') ?? ''),
    modelId: String(shownValue(read, edits, 'llm.model_id') ?? ''),
  })
  const cards = editedCards(edits)
  useDraftPart({
    id: AUTO_PART_ID,
    area: cards,
    label: AUTO_PART_LABEL,
    dirty: cards.length > 0,
    save: async () => {
      const sent = edits
      const body = payloadOf(read, sent, thinking.support)
      if (Object.keys(body).length > 0) await onSave(body)
      setEdits((now) => editsSinceSave(now, sent))
    },
    discard: () => setEdits(NO_EDITS),
  })
  const form = useMemo<AutoForm>(() => ({
    read, edits, readOnly,
    edit: (path, value) => setEdits((previous) => withEdit(read, previous, path, value)),
    pickModel: (provider, modelId) => setEdits((previous) => withModel(read, previous, provider, modelId)),
    pickDashboardsModel: (provider, modelId) => setEdits((previous) => withDashboardsModel(read, previous, provider, modelId)),
    forget: (paths) => setEdits((previous) => withoutPaths(previous, paths)),
    reset: async (path) => {
      await onReset(path)
      setEdits((previous) => withoutPaths(previous, resetGroup(path)))
    },
  }), [read, edits, readOnly, onReset])
  return { form, thinking }
}

export function AutoMain(props: AutoMainProps) {
  const { form, thinking } = useAutoDraft(props)
  const dependsOn = useWhatAutoDependsOn()
  const cardIds = useMemo(() => [dependsOn.cardId, ...CARD_IDS], [dependsOn.cardId])
  const cards = useCardState(cardIds, autoCardStart, KEPT_AS)
  return (
    <AutoFormProvider value={form}>
      <OpenCloseAll cards={cards} />
      <WhatAutoDependsOn state={dependsOn} opening={cards.bind(dependsOn.cardId)} />
      <ModelCard opening={cards.bind('model')} />
      <ThinkingCard opening={cards.bind('thinking')} thinking={thinking} />
      <PersonalityCard opening={cards.bind('personality')} />
      <ActingCard opening={cards.bind('acting')} readOnly={props.readOnly} />
      <HeartbeatCard opening={cards.bind('heartbeat')} />
      <WeeklyReviewCard opening={cards.bind('review')} />
    </AutoFormProvider>
  )
}
