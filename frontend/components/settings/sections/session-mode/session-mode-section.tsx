'use client'

/**
 * PRD-234 S4, PRD-293 US-411 — Settings → Session mode (Platform, the operator's; local edition): whether session
 * mode is on; while it is, the paired computers, pairing a new one, and the two choices that apply at once (the
 * default permission mode, where a folder-less ticket runs), with the two folders and the login beside them.
 * Nothing waits for a Save, so the frame draws no Save bar. A failed read is the failed card with Retry. Every card
 * but the first opens and closes (./use-session-cards.ts).
 */
import { SectionFrame } from '@/components/settings/parts/section-frame'
import type { LoadingCards } from '@/components/settings/parts/section-frame'
import { SettingRow } from '@/components/settings/parts/setting-row'
import { OpenCloseAll, SettingsCard } from '@/components/settings/parts/settings-card'
import type { SectionBodyProps } from '@/components/settings/shell/section-bodies'
import { DefaultFolderCard, PermissionModeCard } from './choice-cards'
import { ConnectCard } from './connect-card'
import { OFF_HELP, OFF_LINE, STATE_LABEL, STATE_LINE, STATE_OFF, STATE_ON, STATE_TITLE } from './copy'
import { HostsList } from './hosts-card'
import type { HostRow, SessionModeSettings } from './session-mode-state'
import { SessionModeSide } from './session-mode-side'
import { useSessionCards } from './use-session-cards'
import { useSessionModeRead } from './use-session-mode-read'
import { useSessionSettingSave } from './use-session-setting-save'

const LOADING_CARDS: LoadingCards = { main: 3, side: 2 }

function StateCard({ enabled }: { readonly enabled: boolean }) {
  return (
    <SettingsCard alwaysOpen title={STATE_TITLE} description={STATE_LINE} testId="session-mode-state">
      <SettingRow
        label={enabled ? STATE_LABEL : OFF_LINE} help={enabled ? undefined : OFF_HELP}
        readOnly value={enabled ? STATE_ON : STATE_OFF} testId="session-mode-on"
      />
    </SettingsCard>
  )
}

interface OnCardsProps {
  readonly hosts: readonly HostRow[]
  readonly settings: SessionModeSettings
  readonly readOnly: boolean
}

function OnCards({ hosts, settings, readOnly }: OnCardsProps) {
  const save = useSessionSettingSave()
  const cards = useSessionCards(hosts)
  return (
    <>
      <StateCard enabled />
      <OpenCloseAll cards={cards.all} />
      <HostsList hosts={hosts} opening={cards.hosts} />
      <ConnectCard readOnly={readOnly} opening={cards.connect} />
      <PermissionModeCard settings={settings} readOnly={readOnly} onSave={save} opening={cards.mode} />
      <DefaultFolderCard settings={settings} readOnly={readOnly} onSave={save} opening={cards.folder} />
    </>
  )
}

export function SessionModeSection({ readOnly }: SectionBodyProps) {
  const session = useSessionModeRead()
  const ready = session.read.state === 'ready'
  const settings = ready && session.enabled ? session.settings : undefined
  const main = !ready ? null : settings
    ? <OnCards hosts={session.hosts ?? []} settings={settings} readOnly={readOnly} />
    : <StateCard enabled={false} />
  return (
    <SectionFrame
      section="session-mode" readOnly={readOnly} read={session.read} loadingCards={LOADING_CARDS}
      main={main} side={settings ? <SessionModeSide settings={settings} /> : null}
    />
  )
}
