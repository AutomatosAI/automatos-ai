'use client'

/**
 * PRD-304 Wave 2: workspace-scoped Share link & Fork-to-Mission actions
 * for the shared DeliverablePreview action row.
 */
import { GitFork, Share2 } from 'lucide-react'
import { useRouter } from 'next/navigation'
import { toast } from 'sonner'

import { Button } from '@/components/ui/button'
import { useWorkspaceOptional } from '@/components/workspace-provider'
import type { Deliverable } from '@/hooks/use-deliverables-api'
import { deliverableHref } from '@/lib/chat/deliverables'

export function deliverableSharePath(deliverableId: string): string {
  return deliverableHref(deliverableId)
}

export function deliverableForkMissionPath(deliverableId: string): string {
  return `/chat?mode=plan&from=deliverable&deliverableId=${encodeURIComponent(deliverableId)}`
}

export function DeliverableCollabActions({ deliverable }: { deliverable: Deliverable }) {
  const router = useRouter()
  const canEdit = useWorkspaceOptional()?.canEdit ?? false

  const handleShare = async () => {
    const url = `${window.location.origin}${deliverableSharePath(deliverable.id)}`
    try {
      await navigator.clipboard.writeText(url)
      toast.success('Workspace link copied')
    } catch {
      toast.error('Could not copy link')
    }
  }

  const handleFork = () => {
    router.push(deliverableForkMissionPath(deliverable.id))
  }

  return (
    <>
      <Button type="button" variant="outline" size="sm" onClick={handleShare} data-testid="deliverable-share-btn">
        <Share2 aria-hidden="true" className="mr-2 h-4 w-4" />
        Share
      </Button>
      {canEdit && (
        <Button type="button" variant="outline" size="sm" onClick={handleFork} data-testid="deliverable-fork-mission-btn">
          <GitFork aria-hidden="true" className="mr-2 h-4 w-4" />
          Fork to Mission
        </Button>
      )}
    </>
  )
}
