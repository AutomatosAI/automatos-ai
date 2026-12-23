'use client'

/**
 * PRD-293 US-408, §4.9 — the operator's card on Settings → Voice, "For the whole install": the install's switch
 * (saved at once), the voice provider's key and the webhook signing key (each saved on its own, D32, as Set or
 * Not set with when and by whom, never a value), and the agent id (saved with the section's Save).
 *
 * The facts come from the section's one read. The writes need the install rows' ids, read on their own: while
 * that read is out the card says so; when it failed the card says so, with Retry, and the workspace's card above
 * stays; when a row has not been seeded the card says how to add it. The operator's right is the install's, not
 * a workspace role, so the card is never drawn read-only.
 */
import { StateChip } from '@/components/settings/parts/chips'
import { SecretField } from '@/components/settings/parts/secret-field'
import { InstallCard } from '@/components/settings/parts/settings-card'
import { SwitchRow } from '@/components/settings/parts/switch-row'
import { settingAnchor } from '@/components/settings/shell/settings-register'
import { LoadFailed } from '@/components/shared/page/page-parts'
import { useDraft } from '@/components/shared/page/draft/draft-registry'
import type { VoiceInstallCard } from '@/lib/voice/live/settings-read'
import { AgentIdRow } from './agent-id-row'
import {
  API_KEY_HELP, API_KEY_LABEL, INSTALL_AREA_ID, INSTALL_CARD_LINE, INSTALL_CARD_TITLE, INSTALL_LOADING,
  INSTALL_READ_FAILED, INSTALL_ROW_MISSING, INSTALL_SWITCH_HELP, INSTALL_SWITCH_LABEL, NOT_SET_UP, NOT_SET_UP_LINE,
  SAVE_SECRET, WEBHOOK_SECRET_HELP, WEBHOOK_SECRET_LABEL, lastSetLine,
} from './copy'
import { API_KEY_KEY, LIVE_ENABLED_KEY, VOICE_CATEGORY, WEBHOOK_SECRET_KEY, hasCardRows } from './install-rows'
import type { InstallVoice } from './use-install-voice'

const NOTE_CLASS = 'm-0 py-4 text-[13px] leading-normal text-muted-foreground'

interface CardProps {
  /** The card's facts, from the section's one read. */
  readonly facts: VoiceInstallCard
  readonly install: InstallVoice
}

function switchHelp(facts: VoiceInstallCard) {
  const when = lastSetLine(facts.live_enabled.set_at, facts.live_enabled.set_by_name)
  return (
    <>
      {INSTALL_SWITCH_HELP}
      {!facts.armed && <span className="block">{NOT_SET_UP_LINE}</span>}
      {when && <span className="block">{when}</span>}
    </>
  )
}

function InstallRows({ facts, install }: CardProps) {
  const { retell_api_key: apiKey, retell_webhook_secret: signingKey, retell_agent_id: agentId } = facts
  return (
    <>
      <SwitchRow
        label={INSTALL_SWITCH_LABEL} help={switchHelp(facts)} checked={facts.live_enabled.on} onSave={install.saveSwitch}
        marks={facts.armed ? undefined : <StateChip tone="warning" testId="voice-not-set-up">{NOT_SET_UP}</StateChip>}
        testId="voice-install-switch" id={settingAnchor(VOICE_CATEGORY, LIVE_ENABLED_KEY)}
      />
      <SecretField
        label={API_KEY_LABEL} help={API_KEY_HELP} isSet={apiKey.is_set} setAt={apiKey.set_at} setBy={apiKey.set_by_name}
        onSave={(value) => install.saveSecret(API_KEY_KEY, value)} onRemove={() => install.removeSecret(API_KEY_KEY)}
        testId="voice-api-key" id={settingAnchor(VOICE_CATEGORY, API_KEY_KEY)}
      />
      <AgentIdRow
        saved={agentId.value ?? ''} setHere={install.agentIdSetHere} setAt={agentId.set_at} setBy={agentId.set_by_name}
        onSave={install.saveAgentId}
      />
      <SecretField
        label={WEBHOOK_SECRET_LABEL} help={WEBHOOK_SECRET_HELP} isSet={signingKey.is_set} setAt={signingKey.set_at}
        setBy={signingKey.set_by_name} saveLabel={SAVE_SECRET}
        onSave={(value) => install.saveSecret(WEBHOOK_SECRET_KEY, value)}
        onRemove={() => install.removeSecret(WEBHOOK_SECRET_KEY)}
        testId="voice-webhook-secret" id={settingAnchor(VOICE_CATEGORY, WEBHOOK_SECRET_KEY)}
      />
    </>
  )
}

function InstallBody({ facts, install }: CardProps) {
  const { rows } = install
  if (rows.state === 'loading') {
    return <p role="status" className={NOTE_CLASS} data-testid="voice-install-loading">{INSTALL_LOADING}</p>
  }
  if (rows.state === 'failed') {
    return (
      <div className="py-4">
        <LoadFailed message={INSTALL_READ_FAILED} onRetry={rows.retry} testId="voice-install-failed" />
      </div>
    )
  }
  if (!hasCardRows(rows.rows)) return <p className={NOTE_CLASS} data-testid="voice-install-missing">{INSTALL_ROW_MISSING}</p>
  return <InstallRows facts={facts} install={install} />
}

export function InstallVoiceCard({ facts, install }: CardProps) {
  const { dirtyAreas } = useDraft()
  return (
    <InstallCard
      alwaysOpen title={INSTALL_CARD_TITLE} description={INSTALL_CARD_LINE}
      unsaved={dirtyAreas.includes(INSTALL_AREA_ID)} testId="voice-install-card"
    >
      <InstallBody facts={facts} install={install} />
    </InstallCard>
  )
}
