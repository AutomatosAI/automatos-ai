'use client'

/**
 * PRD-293 US-411 (§4.11 "Show") — Settings → About (Platform, the operator's): the edition this install runs and
 * the version its API reports (`version` in GET /api/system/health, read once through apiClient). Read only: it
 * has nothing to save, so the frame draws no Save bar and never asks before leaving.
 *
 * The example of a read-only section (PRD-293 §4.5): every row is `SettingRow readOnly` with its value as text,
 * and the read goes through the frame, so a failed read is the failed card with Retry, never a blank page. A
 * failed read is logged, as the old version line did, and no version is made up.
 */
import { useQuery } from '@tanstack/react-query'

import { EDITION_LABELS, reportedVersion } from '@/lib/settings/install-version'
import { SectionFrame } from '@/components/settings/parts/section-frame'
import type { LoadingCards } from '@/components/settings/parts/section-frame'
import { sectionReadOf } from '@/components/settings/parts/section-read'
import { SettingRow } from '@/components/settings/parts/setting-row'
import { SettingsCard } from '@/components/settings/parts/settings-card'
import type { SectionBodyProps } from '@/components/settings/shell/section-bodies'
import { systemConfigQueryKeys } from '@/hooks/use-system-config-api'
import { apiClient } from '@/lib/api-client'
import { authEdition } from '@/lib/auth-edition'
import type { AuthEdition } from '@/lib/auth-edition'
import { EDITION_LABEL, FAILED_DETAIL, INSTALL_LINE, INSTALL_TITLE, VERSION_LABEL, VERSION_NOT_REPORTED } from './copy'

const LOADING_CARDS: LoadingCards = { main: 1, side: 0 }

/** GET /api/system/health; a failure is logged, then answered as the read's failure. */
async function readHealth(): Promise<unknown> {
  try {
    return await apiClient.getSystemHealth()
  } catch (error) {
    console.warn('[about] the API did not report its version:', error)
    throw error
  }
}

function InstallCardRows({ edition, version }: { readonly edition: AuthEdition; readonly version: string | null }) {
  return (
    <SettingsCard alwaysOpen title={INSTALL_TITLE} description={INSTALL_LINE} testId="about-install">
      <SettingRow label={EDITION_LABEL} readOnly value={EDITION_LABELS[edition]} testId="about-edition" />
      <SettingRow label={VERSION_LABEL} readOnly value={version ?? VERSION_NOT_REPORTED} testId="about-version" />
    </SettingsCard>
  )
}

export interface AboutSectionProps extends SectionBodyProps {
  /** The edition this web app was built for; the app's own by default. */
  readonly edition?: AuthEdition
}

export function AboutSection({ readOnly, edition = authEdition }: AboutSectionProps) {
  const health = useQuery({
    queryKey: systemConfigQueryKeys.health,
    queryFn: readHealth,
    refetchOnWindowFocus: false,
  })
  return (
    <SectionFrame
      section="about" readOnly={readOnly} read={sectionReadOf([health], FAILED_DETAIL)} loadingCards={LOADING_CARDS}
      main={<InstallCardRows edition={edition} version={reportedVersion(health.data)} />}
    />
  )
}
