'use client'

import { useEffect } from 'react'
import { notFound, useParams, useRouter } from 'next/navigation'
import { MainLayout } from '@/components/layout/main-layout'
import { ErrorState, LoadingState } from '@/components/shared'
import { useWorkspace } from '@/components/workspace-provider'
import { roomHref } from '@/lib/rooms/links'

/**
 * PRD-312 Track B (US-312-05) — `/rooms/<uuid>` permalink redirect: validates workspace.rooms and canonical RFC-4122
 * UUID syntax, then replaces the URL with the canonical `/rooms?room=<uuid>` address. Invalid IDs or disabled
 * workspaces render the app's normal not-found page.
 */
export const dynamic = 'force-dynamic'

const WORKSPACE_FAILED = 'Your workspace could not be loaded.'
const RFC4122_UUID_RE = /^[0-9a-f]{8}-[0-9a-f]{4}-[1-5][0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$/i

function roomIdOf(params: Record<string, string | string[]> | null): string {
  const id = params?.roomId
  return typeof id === 'string' ? id : ''
}

function RoomRedirect({ roomId }: { readonly roomId: string }) {
  const router = useRouter()
  useEffect(() => {
    router.replace(roomHref(roomId))
  }, [router, roomId])
  return <LoadingState variant="page" label="Opening the room" />
}

function RoomPermalinkGate({ roomId }: { readonly roomId: string }) {
  const { workspace, isLoading, error, refreshWorkspace } = useWorkspace()
  if (isLoading && !workspace) return <LoadingState variant="page" label="Loading the rooms" />
  if (!workspace) {
    return (
      <ErrorState
        title="Rooms failed to load"
        description={error ? WORKSPACE_FAILED : undefined}
        onRetry={() => void refreshWorkspace()}
      />
    )
  }
  if (workspace.rooms !== true || !RFC4122_UUID_RE.test(roomId)) notFound()
  return <RoomRedirect roomId={roomId} />
}

export default function RoomPermalinkPage() {
  const roomId = roomIdOf(useParams())
  return (
    <MainLayout>
      <div className="h-[calc(100dvh-5rem)] md:h-[calc(100vh-8rem)]">
        <RoomPermalinkGate roomId={roomId} />
      </div>
    </MainLayout>
  )
}
