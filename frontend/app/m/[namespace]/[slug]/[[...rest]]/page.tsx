'use client'

import { useParams } from 'next/navigation'

import { MainLayout } from '@/components/layout/main-layout'
import { ModulePageHost } from '@/components/modules/module-page-host'
import { usePageAPI } from '@/hooks/use-page-api'
import { moduleIdOf } from '@/lib/modules/labels'
import { pagePathOf } from '@/lib/modules/module-pages'

/**
 * PRD-288 Wave 1 (US-105) and Wave 2 (US-203, §10.4) — a module's pages live under
 * /m/<namespace>/<slug>/ (§4.2). The rest of the address is the page's path: a built-in page the
 * module's row names at that path draws its screen; any other path opens the host's plain page for
 * the module `<namespace>.<slug>`. Either is inside MainLayout like every other top-level page, so
 * it wears whichever theme is active.
 */
export default function ModulePage() {
  usePageAPI('module')
  const params = useParams()
  const moduleId = moduleIdOf(String(params?.namespace ?? ''), String(params?.slug ?? ''))
  const path = pagePathOf(params?.rest)

  return (
    <MainLayout>
      <ModulePageHost moduleId={moduleId} path={path} />
    </MainLayout>
  )
}
