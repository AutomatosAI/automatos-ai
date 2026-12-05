'use client'

/**
 * PRD-293 US-408, US-211 — Settings → Voice (Connections): the workspace's Auto Live switch for every reader, and
 * for the operator one more card "For the whole install" with the install's switch, the voice provider's key,
 * the agent id and the webhook signing key (§4.9), in the form shape.
 *
 * The section's first read is its one read (`GET /api/voice/live-status`): its loading shape, or its failed card
 * with Retry. Managers change the workspace's switch; editors and viewers read it (D29). The operator's card is
 * the install's, a right separate from the workspace role, so an operator who only reads this workspace still
 * changes it. Only the agent id takes part in a Save, so only the operator's view has a Save bar; every switch
 * and secret saves on its own.
 */
import { SectionFrame } from '@/components/settings/parts/section-frame'
import type { LoadingCards } from '@/components/settings/parts/section-frame'
import type { SectionBodyProps } from '@/components/settings/shell/section-bodies'
import type { DraftArea } from '@/components/shared/page/draft/draft-registry'
import { INSTALL_AREA_ID, INSTALL_CARD_TITLE } from './copy'
import { InstallVoiceCard } from './install-voice-card'
import { useInstallVoice } from './use-install-voice'
import type { InstallVoice } from './use-install-voice'
import { useVoiceRead } from './use-voice-read'
import type { VoiceRead } from './use-voice-read'
import { VoiceSide } from './voice-side'
import { WorkspaceVoiceCard } from './workspace-voice-card'

/** The operator's card is the one card that takes part in Save (the agent id). */
const INSTALL_AREAS: readonly DraftArea[] = [{ id: INSTALL_AREA_ID, label: INSTALL_CARD_TITLE }]
const LOADING_CARDS: LoadingCards = { main: 1, side: 2 }
const OPERATOR_LOADING_CARDS: LoadingCards = { main: 2, side: 3 }

interface VoiceFrameProps {
  readonly readOnly: boolean
  readonly voice: VoiceRead
  /** The operator's writes; null when the person is not the operator. */
  readonly install: InstallVoice | null
}

function VoiceFrame({ readOnly, voice, install }: VoiceFrameProps) {
  /** The read's answer once the section may draw it. */
  const shown = voice.read.state === 'ready' ? voice.data : undefined
  /** The card is drawn when the server answered it, which it does for the operator only. */
  const facts = install ? shown?.install ?? null : null
  const operator = facts ? install : null
  return (
    <SectionFrame
      section="voice"
      areas={operator ? INSTALL_AREAS : undefined}
      readOnly={readOnly && !operator}
      read={voice.read}
      loadingCards={install ? OPERATOR_LOADING_CARDS : LOADING_CARDS}
      main={shown ? (
        <>
          <WorkspaceVoiceCard voice={shown} readOnly={readOnly} onSave={voice.saveWorkspaceSwitch} />
          {operator && facts && <InstallVoiceCard facts={facts} install={operator} />}
        </>
      ) : null}
      side={shown ? <VoiceSide voice={shown} install={operator} /> : null}
    />
  )
}

/** The operator's view: the install's rows are read only here, as their route is the operator's. */
function OperatorVoice({ readOnly }: { readonly readOnly: boolean }) {
  const voice = useVoiceRead()
  const install = useInstallVoice(voice.readAgain)
  return <VoiceFrame readOnly={readOnly} voice={voice} install={install} />
}

function WorkspaceVoice({ readOnly }: { readonly readOnly: boolean }) {
  const voice = useVoiceRead()
  return <VoiceFrame readOnly={readOnly} voice={voice} install={null} />
}

export function VoiceSection({ isOperator, readOnly }: SectionBodyProps) {
  return isOperator ? <OperatorVoice readOnly={readOnly} /> : <WorkspaceVoice readOnly={readOnly} />
}
