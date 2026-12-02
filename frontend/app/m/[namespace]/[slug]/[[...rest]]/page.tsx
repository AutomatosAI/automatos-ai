'use client'

import { useParams } from 'next/navigation'

import { MainLayout } from '@/components/layout/main-layout'
import { ModulePlainPage } from '@/components/modules/module-plain-page'
import { usePageAPI } from '@/hooks/use-page-api'
import { moduleIdOf } from '@/lib/modules/labels'

/**
 * PRD-288 Wave 1 (US-105) — a module's pages live under /m/<namespace>/<slug>/ (§4.2). Until a module
 * brings its own (Wave 2 built-in, Wave 3 described), every path under it opens the host's plain page
 * for the module `<namespace>.<slug>`, inside MainLayout like every other top-level page, so it wears
 * whichever theme is active.
 */
export default function ModulePage() {
  usePageAPI('module')
  const params = useParams()
  const moduleId = moduleIdOf(String(params?.namespace ?? ''), String(params?.slug ?? ''))

  return (
    <MainLayout>
      <ModulePlainPage moduleId={moduleId} />
    </MainLayout>
  )
}
