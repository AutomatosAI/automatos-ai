'use client'

import { useCallback } from 'react'
import { useSearchParams, useRouter } from 'next/navigation'
import { ArrowLeft, FolderTree, Loader2 } from 'lucide-react'

import { useEscapeToLeave } from '@/components/deliverables/use-escape-to-leave'
import { MainLayout } from '@/components/layout/main-layout'
import { WorkspaceExplorer } from '@/components/workspace/WorkspaceExplorer'
import { useWorkspace } from '@/components/workspace-provider'
import { usePageAPI } from '@/hooks/use-page-api'
import { Button } from '@/components/ui/button'
import { PageHeader } from '@/components/shared'

/** The page this one is opened from. */
const OUTPUTS_HREF = '/deliverables?tab=outputs'

/**
 * /deliverables/explorer — Full-page workspace file browser.
 *
 * Renders the existing WorkspaceExplorer (file tree + editor + terminal)
 * in viewport-full mode. The Deliverables tab strip is hidden here — this
 * is a mode switch, not a tab within the Deliverables page.
 *
 * Supports ?path=... deep-linking (passed through to WorkspaceExplorer).
 */
export default function ExplorerPage() {
  usePageAPI('workspace')
  const { workspace, isLoading } = useWorkspace()
  const searchParams = useSearchParams()
  const router = useRouter()

  const pathParam = searchParams?.get('path') ?? null

  const leave = useCallback(() => router.push(OUTPUTS_HREF), [router])
  // Escape closes this full-page view, unless the person is at work in it
  const escapeToLeave = useEscapeToLeave(leave)

  return (
    <MainLayout>
      {isLoading || !workspace ? (
        <div className="flex items-center justify-center h-[calc(100vh-4rem)]">
          <Loader2 className="h-6 w-6 animate-spin text-muted-foreground" />
        </div>
      ) : (
        <div className="h-[calc(100vh-4rem)] flex flex-col">
          {/* Header — Back button + title */}
          <div className="px-4 py-2 border-b border-border/30">
            <PageHeader
              title="Workspace"
              titleAccent="Explorer"
              eyebrow="Outputs · file tree"
              lede="A live view of every file your workforce wrote, in the layout your agents chose. Open, edit, or download from here."
              actions={
                <Button
                  variant="ghost"
                  size="sm"
                  className="gap-1.5 text-muted-foreground hover:text-foreground"
                  onClick={leave}
                >
                  <ArrowLeft className="h-3.5 w-3.5" />
                  Back to Deliverables
                </Button>
              }
            />
          </div>

          {/* WorkspaceExplorer fills remaining space */}
          <div className="flex-1 min-h-0" {...escapeToLeave}>
            <WorkspaceExplorer
              workspaceId={workspace.id}
              initialFilePath={pathParam}
              className="h-full"
            />
          </div>
        </div>
      )}
    </MainLayout>
  )
}
