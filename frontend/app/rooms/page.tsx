'use client'

import { Suspense } from 'react'
import { notFound } from 'next/navigation'
import { MainLayout } from '@/components/layout/main-layout'
import { RoomsScreen } from '@/components/rooms/rooms-screen'
import { ErrorState, LoadingState } from '@/components/shared'
import { useWorkspace } from '@/components/workspace-provider'

/**
 * PRD-289 Wave 1 (US-108) — the Rooms page: people and agents together (D1). It is host-owned (D9: no theme can replace
 * /rooms; a theme's frame draws around it through MainLayout). It is there only while the install has rooms on
 * (`GET /api/workspaces/current` → `rooms`); otherwise the address is the app's normal not-found, as the menu item is
 * hidden.
 */
export const dynamic = 'force-dynamic'

const WORKSPACE_FAILED = 'Your workspace could not be loaded.'

function RoomsGate() {
  const { workspace, isLoading, error, refreshWorkspace } = useWorkspace()
  if (isLoading && !workspace) return <LoadingState variant="page" label="Loading the rooms" />
  if (!workspace) {
    return <ErrorState title="Rooms failed to load" description={error ? WORKSPACE_FAILED : undefined} onRetry={() => void refreshWorkspace()} />
  }
  if (workspace.rooms !== true) notFound()
  return (
    <Suspense fallback={<LoadingState variant="page" label="Loading the rooms" />}>
      <RoomsScreen />
    </Suspense>
  )
}

export default function RoomsPage() {
  return (
    <MainLayout>
      <div className="h-[calc(100dvh-5rem)] md:h-[calc(100vh-8rem)]">
        <RoomsGate />
      </div>
    </MainLayout>
  )
}
