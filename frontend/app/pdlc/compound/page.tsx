'use client'

import { PdlcLessonsPage } from '@/components/pdlc/front/lessons-page'
import { PdlcPage } from '@/components/pdlc/front/pdlc-page'

export const dynamic = 'force-dynamic'

export default function LessonsPage() {
  return <PdlcPage wide><PdlcLessonsPage /></PdlcPage>
}
