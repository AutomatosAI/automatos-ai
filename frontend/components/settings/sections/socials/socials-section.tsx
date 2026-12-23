'use client'

/**
 * PRD-293 US-408 — Settings → Socials (Connections): the workspace's switch for every reader, and for the
 * operator one more card "For the whole install" with the install's switch (§4.9), in the form shape.
 *
 * Every control here is a switch that saves at once, so nothing takes part in a Save and the section draws no
 * Save bar. The section's first read is the workspace's: its loading shape, or its failed card with Retry. The
 * operator's card reads the install's rows on its own and says when that read failed. Managers change the
 * workspace's switch; editors and viewers read it (D29) and never see the operator's card.
 */
import { SectionFrame } from '@/components/settings/parts/section-frame'
import type { LoadingCards } from '@/components/settings/parts/section-frame'
import type { SectionBodyProps } from '@/components/settings/shell/section-bodies'
import { InstallSocialsCard } from './install-socials-card'
import { SocialsSide } from './socials-side'
import { useInstallSocials } from './use-install-socials'
import type { InstallSocials } from './use-install-socials'
import { useWorkspaceSocials } from './use-workspace-socials'
import { WorkspaceSocialsCard } from './workspace-socials-card'

const LOADING_CARDS: LoadingCards = { main: 1, side: 1 }
const OPERATOR_LOADING_CARDS: LoadingCards = { main: 2, side: 2 }

interface SocialsFrameProps {
  readonly readOnly: boolean
  /** The install's part; null when the person is not the operator. */
  readonly install: InstallSocials | null
}

function SocialsFrame({ readOnly, install }: SocialsFrameProps) {
  const socials = useWorkspaceSocials()
  const ready = socials.read.state === 'ready'
  return (
    <SectionFrame
      section="socials" readOnly={readOnly} read={socials.read}
      loadingCards={install ? OPERATOR_LOADING_CARDS : LOADING_CARDS}
      main={ready ? (
        <>
          <WorkspaceSocialsCard
            available={socials.available} enabled={socials.enabled} readOnly={readOnly} onSave={socials.save}
          />
          {install && <InstallSocialsCard install={install} />}
        </>
      ) : null}
      side={ready ? <SocialsSide install={install} /> : null}
    />
  )
}

/** The operator's view: the install's rows are read only here, as their route is the operator's. */
function OperatorSocials({ readOnly }: { readonly readOnly: boolean }) {
  const install = useInstallSocials()
  return <SocialsFrame readOnly={readOnly} install={install} />
}

export function SocialsSection({ isOperator, readOnly }: SectionBodyProps) {
  return isOperator ? <OperatorSocials readOnly={readOnly} /> : <SocialsFrame readOnly={readOnly} install={null} />
}
