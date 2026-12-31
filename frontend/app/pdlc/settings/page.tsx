'use client'

import { PdlcSettingsPage } from '@/components/pdlc/front/settings-page'
import { PdlcPage } from '@/components/pdlc/front/pdlc-page'

export const dynamic = 'force-dynamic'

export default function SettingsPage() {
  return <PdlcPage><PdlcSettingsPage /></PdlcPage>
}
