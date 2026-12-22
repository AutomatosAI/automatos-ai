'use client'

/**
 * PRD-288 Wave 1 (US-105, §9.4) — the host's own plain page for a module, at /m/<namespace>/<slug> and
 * any path under it no page of the module names (built-in pages since Wave 2, described pages since
 * Wave 3: an address no page names lists them all). It shows the module's name, version and state, the
 * parts it has (socket, form and file names), any part left out and the module it waits for, and, when
 * the caller can't use it, why, with a link to Settings › Modules. A module the install does not know (404) is the shared empty state.
 *
 * It renders inside MainLayout, so it wears whichever theme is active; it adds no theme slot.
 */
import Link from 'next/link'
import { Package } from 'lucide-react'

import { EmptyState, ErrorState, LoadingState, PageHeader } from '@/components/shared'
import { Badge } from '@/components/ui/badge'
import { Button } from '@/components/ui/button'
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/card'
import { isUnknownModule, useModule } from '@/hooks/use-modules'
import {
  CANNOT_USE_LEAD,
  MODULES_SETTINGS_HREF,
  NOT_REVIEWED,
  OPEN_MODULES_SETTINGS,
  PAGE_EYEBROW,
  PAGE_NOT_HERE,
  PAGE_NOT_YET,
  PAGE_PARTS,
  READ_ONLY_WORKS,
  STATE_BADGE_VARIANTS,
  STATE_LABELS,
  UNKNOWN_MODULE,
  UNKNOWN_MODULE_HINT,
  notVisibleReasons,
} from '@/lib/modules/labels'
import { modulePagesOf } from '@/lib/modules/module-pages'
import type { ModuleRow } from '@/lib/modules/types'
import { themeErrorMessage } from '@/lib/theme-host/api'

import { ModulePartsList } from './module-parts-list'

function SettingsLink() {
  return (
    <Button asChild size="sm" variant="outline">
      <Link href={MODULES_SETTINGS_HREF}>{OPEN_MODULES_SETTINGS}</Link>
    </Button>
  )
}

/** Why the caller can't use the module, and where it is switched on. A built-in or described page says it too. */
export function CannotUse({ row }: { row: ModuleRow }) {
  return (
    <Card data-testid="module-cannot-use">
      <CardHeader>
        <CardTitle>{CANNOT_USE_LEAD}</CardTitle>
      </CardHeader>
      <CardContent className="space-y-3">
        {notVisibleReasons(row).map((reason, index) => (
          <p key={index} className="text-sm text-muted-foreground">
            {reason}
          </p>
        ))}
        <SettingsLink />
      </CardContent>
    </Card>
  )
}

/** The module's pages, by label, in the manifest's order, for an address no page names. */
function PageLinks({ row }: { row: ModuleRow }) {
  return (
    <div className="space-y-2" data-testid="module-page-links">
      <p className="text-sm text-muted-foreground">{PAGE_NOT_HERE}</p>
      <ul className="space-y-1 text-sm">
        {modulePagesOf(row).map(({ page }) => (
          <li key={page.id}>
            <Link href={page.href} className="font-medium text-foreground underline">
              {page.label}
            </Link>
          </li>
        ))}
      </ul>
    </div>
  )
}

function ModuleFacts({ row, path }: { row: ModuleRow; path: string }) {
  const hasPages = path !== '' && modulePagesOf(row).length > 0
  return (
    <Card data-testid="module-facts">
      <CardHeader>
        <CardTitle className="flex flex-wrap items-center gap-2">
          {row.name} <span className="text-sm font-normal text-muted-foreground">{row.version}</span>
          <Badge variant={STATE_BADGE_VARIANTS[row.state]} data-testid="module-state">
            {STATE_LABELS[row.state]}
          </Badge>
          {!row.reviewed && <Badge variant="secondary">{NOT_REVIEWED}</Badge>}
        </CardTitle>
        <CardDescription>{row.publisher}</CardDescription>
      </CardHeader>
      <CardContent className="space-y-3">
        {row.state === 'read_only' && <p className="text-sm text-muted-foreground">{READ_ONLY_WORKS}</p>}
        {hasPages ? <PageLinks row={row} /> : <p className="text-sm text-muted-foreground">{PAGE_NOT_YET}</p>}
        <p className="text-sm font-medium text-foreground">{PAGE_PARTS}</p>
        <ModulePartsList parts={row.parts} />
      </CardContent>
    </Card>
  )
}

/** `path` is the rest of the address after the module's own: '' for the module's own page. */
export function ModulePlainPage({ moduleId, path = '' }: { moduleId: string; path?: string }) {
  const query = useModule(moduleId)

  if (query.isLoading) return <LoadingState variant="page" label="Loading module…" />
  if (!query.data) {
    if (query.isError && !isUnknownModule(query.error)) {
      return <ErrorState description={themeErrorMessage(query.error)} onRetry={() => void query.refetch()} />
    }
    return <EmptyState icon={Package} title={UNKNOWN_MODULE} description={UNKNOWN_MODULE_HINT} action={<SettingsLink />} />
  }
  const row = query.data

  return (
    <div className="space-y-6">
      <PageHeader eyebrow={PAGE_EYEBROW} title={row.name} titleAccent="" subtitle={row.description} />
      {!row.visible && <CannotUse row={row} />}
      <ModuleFacts row={row} path={path} />
    </div>
  )
}
