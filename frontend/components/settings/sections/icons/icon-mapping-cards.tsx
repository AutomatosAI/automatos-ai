'use client'

/**
 * PRD-293 US-410 — the icon list, one card per group of places, each place a row with its icon and the icon
 * picker. The four cards are one part of the section's draft: a change marks its card "Unsaved" and names it on
 * the Save bar, Save sends the list as read with only the changed places set, a refused save keeps the changes,
 * and Discard puts every place back. Read-only, each row says the icon's name. Every card starts closed, saying how
 * many of its places have an icon (PRD-315 1.13).
 */
import { useState } from 'react'

import { OpenCloseAll, SettingsCard } from '@/components/settings/parts/settings-card'
import { SettingRow } from '@/components/settings/parts/setting-row'
import { useCardState } from '@/components/settings/parts/use-card-state'
import type { CardOpening } from '@/components/settings/parts/use-card-state'
import { IconSelector } from '@/components/shared/icon-selector'
import { PremiumIcon } from '@/components/shared/premium-icon'
import { editsSinceSave } from '@/components/settings/parts/edits-since-save'
import { useDraftPart } from '@/components/shared/page/draft/draft-registry'
import { ICON_GROUPS, MAPPINGS_PART_LABEL, groupSummary } from './copy'
import type { IconGroup, IconPlace } from './copy'
import { assignedIn, changedGroups, choiceAt, mappingsToSave, withChoice } from './icon-mappings'
import type { IconChoice, IconMappings } from './icon-mappings'

const MAPPINGS_PART_ID = 'icon-list'
const GROUP_IDS: readonly string[] = ICON_GROUPS.map((group) => group.id)
/** Where the open cards are kept in this browser. */
const KEPT_AS = 'settings.icons'
const ROW_ICON_SIZE = 18
const PICKER_CLASS = 'h-9 w-[140px] text-xs'
const NO_EDITS: IconMappings = {}

function IconMark({ choice }: { readonly choice: IconChoice }) {
  if (!choice) return <span className="h-[18px] w-[18px] shrink-0 rounded bg-secondary" aria-hidden="true" />
  return <PremiumIcon name={choice} size={ROW_ICON_SIZE} className="shrink-0" />
}

interface PlaceRowProps {
  readonly place: IconPlace
  readonly choice: IconChoice
  readonly readOnly: boolean
  readonly onChoose: (choice: IconChoice) => void
}

/** The picker's button shows the icon chosen; read-only, the row says its name beside it. */
function PlaceRow({ place, choice, readOnly, onChoose }: PlaceRowProps) {
  const value = choice ? <span className="inline-flex items-center gap-2"><IconMark choice={choice} />{choice}</span> : null
  return (
    <SettingRow
      label={place.label} readOnly={readOnly} value={value} testId={`icon-place-${place.id}`}
      control={<IconSelector value={choice} onChange={onChoose} triggerLabel="" triggerClassName={PICKER_CLASS} compact />}
    />
  )
}

interface GroupCardProps {
  readonly group: IconGroup
  readonly saved: IconMappings
  readonly edits: IconMappings
  readonly unsaved: boolean
  readonly readOnly: boolean
  readonly opening: CardOpening
  readonly onChoose: (place: string, choice: IconChoice) => void
}

function GroupCard({ group, saved, edits, unsaved, readOnly, opening, onChoose }: GroupCardProps) {
  const shown = mappingsToSave(saved, edits)
  const { assigned, of } = assignedIn([group], shown)
  return (
    <SettingsCard
      title={group.title} description={group.description} summary={groupSummary(assigned, of)} unsaved={unsaved}
      testId={`icon-group-${group.id}`} {...opening}
    >
      {group.places.map((place) => (
        <PlaceRow key={place.id} place={place} choice={choiceAt(saved, edits, place.id)} readOnly={readOnly}
          onChoose={(choice) => onChoose(place.id, choice)} />
      ))}
    </SettingsCard>
  )
}

export interface IconMappingCardsProps {
  /** The list as read. */
  readonly saved: IconMappings
  readonly readOnly: boolean
  /** Stores the whole list; rejects when the server refused it. */
  readonly onSave: (next: IconMappings) => Promise<void>
}

export function IconMappingCards({ saved, readOnly, onSave }: IconMappingCardsProps) {
  const [edits, setEdits] = useState<IconMappings>(NO_EDITS)
  const cards = useCardState(GROUP_IDS, 'closed', KEPT_AS)
  const changed = changedGroups(ICON_GROUPS, edits)
  useDraftPart({
    id: MAPPINGS_PART_ID,
    area: changed,
    label: MAPPINGS_PART_LABEL,
    dirty: changed.length > 0,
    save: async () => {
      const sent = edits
      await onSave(mappingsToSave(saved, sent))
      setEdits((now) => editsSinceSave(now, sent))
    },
    discard: () => setEdits(NO_EDITS),
  })
  const choose = (place: string, choice: IconChoice) => setEdits((previous) => withChoice(saved, previous, place, choice))
  return (
    <>
      <OpenCloseAll cards={cards} />
      {ICON_GROUPS.map((group) => (
        <GroupCard key={group.id} group={group} saved={saved} edits={edits} unsaved={changed.includes(group.id)}
          readOnly={readOnly} opening={cards.bind(group.id)} onChoose={choose} />
      ))}
    </>
  )
}
