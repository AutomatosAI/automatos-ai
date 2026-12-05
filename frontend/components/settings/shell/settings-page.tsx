'use client'

/**
 * PRD-293 §4.1, §4.5 (US-301, US-303) — the Settings page: the section list beside the open section.
 *
 * - 1280 and wider: the list in a 248px column, the open section beside it.
 * - 768 to 1279: the list folds into a switcher at the top of the section ("Group / Section").
 * - Below 768: `/settings` is the list; a section has a back arrow to it.
 * `/settings` opens the first section the person has on a wider screen. Both routes draw this page
 * (app/settings/page.tsx, app/settings/[...section]/page.tsx); the section comes from the address.
 * Which sections the person has waits on the server's edition read: loading until it answers, the failed card
 * with Retry if it fails (./settings-edition-gate.tsx), never a guess.
 */
import { useMemo } from 'react'

import { MainLayout } from '@/components/layout/main-layout'
import { useIsBelowWidth } from '@/hooks/use-below-width'
import { usePageAPI } from '@/hooks/use-page-api'
import { firstSettingsSection, settingsGroupsFor } from '@/lib/settings/sections'
import type {
  SettingsAddress, SettingsGroupView, SettingsPerson, SettingsSectionId, SettingsSectionView,
} from '@/lib/settings/sections'

import { AdvancedCard } from './advanced/advanced-card'
import { REBUILT_SECTIONS, SectionBody, sectionHeadAction } from './section-bodies'
import { PhoneBackLink, SectionSwitcher } from './section-switcher'
import { SectionView } from './section-view'
import { LOADING_SETTINGS, SECTIONS_LABEL, SETTINGS_TITLE } from './settings-copy'
import { SettingsEditionGate } from './settings-edition-gate'
import { SettingsNavBody, SettingsSectionNav } from './settings-nav'
import { useSettingsAddress } from './use-settings-address'
import { useSettingsPerson } from './use-settings-person'

/** Below this width the phone layout is drawn: the list first (Tailwind's `md`). */
export const PHONE_WIDTH_PX = 768
/** The server draws the wider layout; a phone's browser corrects it on its first render. */
const PHONE_ON_SERVER = false

/** The content column scrolls itself only where the shell gives it a definite height (the agent page's rule). */
const CONTENT_SCROLLS_IN_FULL_BLEED =
  '[.sh-fullbleed_&]:min-h-0 [.sh-fullbleed_&]:overflow-y-auto [[data-bleed]_&]:min-h-0 [[data-bleed]_&]:overflow-y-auto'

interface OpenView extends SettingsSectionView {
  readonly groupLabel: string
}

function openViewOf(groups: readonly SettingsGroupView[], openId: SettingsSectionId): OpenView | null {
  for (const group of groups) {
    const view = group.sections.find((candidate) => candidate.section.id === openId)
    if (view) return { ...view, groupLabel: group.label }
  }
  return null
}

function SettingsLoading() {
  return (
    <div role="status" aria-busy="true" className="p-8 text-sm text-muted-foreground" data-testid="settings-loading">
      {LOADING_SETTINGS}
    </div>
  )
}

function PhoneList({ groups }: { readonly groups: readonly SettingsGroupView[] }) {
  return (
    <div className="flex w-full flex-col" data-testid="settings-phone-list">
      <h1 className="m-0 px-4 pb-3 pt-5 font-serif text-[26px] font-medium leading-tight text-foreground">
        {SETTINGS_TITLE}
      </h1>
      <nav aria-label={SECTIONS_LABEL} className="flex flex-col gap-1.5 px-3 pb-6">
        <SettingsNavBody groups={groups} openId={null} variant="phone" />
      </nav>
    </div>
  )
}

interface SettingsShellProps {
  readonly groups: readonly SettingsGroupView[]
  readonly openId: SettingsSectionId
  readonly isOperator: boolean
}

function SettingsShell({ groups, openId, isOperator }: SettingsShellProps) {
  const open = openViewOf(groups, openId)
  if (!open) return <SettingsLoading />
  const readOnly = open.access === 'read'
  return (
    <div className="flex min-h-0 w-full flex-1" data-testid="settings-page">
      <SettingsSectionNav groups={groups} openId={openId} className="hidden xl:flex" />
      <div className={`relative flex min-w-0 flex-1 flex-col ${CONTENT_SCROLLS_IN_FULL_BLEED}`}>
        <SectionSwitcher groups={groups} section={open.section} groupLabel={open.groupLabel} />
        <PhoneBackLink />
        <SectionView
          key={openId} section={open.section} groupLabel={open.groupLabel} access={open.access}
          rebuilt={REBUILT_SECTIONS.has(openId)} action={sectionHeadAction({ id: openId, isOperator, readOnly })}
          advanced={<AdvancedCard section={openId} isOperator={isOperator} />}
        >
          <SectionBody id={openId} isOperator={isOperator} readOnly={readOnly} />
        </SectionView>
      </div>
    </div>
  )
}

function SettingsContent({ person, address }: { readonly person: SettingsPerson | null; readonly address: SettingsAddress | null }) {
  const isPhone = useIsBelowWidth(PHONE_WIDTH_PX, PHONE_ON_SERVER)
  const groups = useMemo(() => (person ? settingsGroupsFor(person) : []), [person])
  if (!person || !address || address.kind === 'replace') return <SettingsLoading />
  if (address.kind === 'home' && isPhone) return <PhoneList groups={groups} />
  const openId = address.kind === 'section' ? address.section : firstSettingsSection(person)
  return <SettingsShell groups={groups} openId={openId} isOperator={person.isOperator} />
}

export function SettingsPage() {
  usePageAPI('settings')
  const person = useSettingsPerson()
  const address = useSettingsAddress(person)
  return (
    <MainLayout fullBleed>
      <SettingsEditionGate>
        <SettingsContent person={person} address={address} />
      </SettingsEditionGate>
    </MainLayout>
  )
}
