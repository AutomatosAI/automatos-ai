/**
 * DeliverablePreview (PRD-129: Workspace Outputs Hub)
 * =====================================================
 *
 * Slide-over sheet that shows a single deliverable's content, its tags as chips
 * (7 Oct), and Download, Delete, "Open in Explorer" and, for a document, "Add to
 * Knowledge" (F354) actions (deliverable-preview-actions.tsx). Fetches full content via useDeliverable
 * with include_content=true. All rendering is delegated to the shared
 * FilePreview component so Outputs, Chat, and Explorer stay aligned.
 */

'use client'

import { useCallback, useEffect, useRef, useState } from 'react'
import { useRouter } from 'next/navigation'
import { formatDistanceToNow } from 'date-fns'
import { Download, FileWarning, Loader2, Minimize2 } from 'lucide-react'
import {
  FilePreview,
  inferPreviewType,
} from '@/components/widgets/FileWidget/FilePreview'

import {
  Sheet,
  SheetContent,
  SheetHeader,
  SheetTitle,
} from '@/components/ui/sheet'
import { Button } from '@/components/ui/button'
import {
  useDeliverable,
  type Deliverable,
} from '@/hooks/use-deliverables-api'
import { useApiFileDownload } from '@/hooks/use-api-file-download'
import { DEFAULT_FILENAME, deliverableDownloadUrl, deliverableFilename, deliverableFileUrl } from '@/lib/deliverables/download'
import { DeleteDeliverableQuestion } from './delete-deliverable-question'
import { DeliverablePreviewActions } from './deliverable-preview-actions'
import { DeliverableTags } from './deliverable-tags'
import { usePreviewFullscreen } from './use-preview-fullscreen'

interface DeliverablePreviewProps {
  deliverableId: string | null
  open: boolean
  onOpenChange: (open: boolean) => void
}

// ============= HELPERS =============

/**
 * Derive a FilePreview-compatible type for a deliverable. Combines deliverable
 * metadata (artifact_type, file_type) with the filename-based inference used
 * by the shared FilePreview component, so the three preview surfaces
 * (Chat, Outputs, Explorer) stay aligned.
 */
function getPreviewTypeForDeliverable(d: Deliverable) {
  if (d.artifact_type === 'report') return 'markdown' as const
  if (d.artifact_type === 'video') return 'video' as const
  return inferPreviewType(
    d.file_name || d.file_path || '',
    d.file_type || '',
  )
}

/**
 * F373: a PDF (or HTML page) renders in a frame with no height of its own, so its
 * box must fill the panel; an image, a report or a sheet keeps its natural height.
 */
const FILL_PANEL_TYPES: ReadonlySet<string> = new Set(['pdf', 'html'])

function fillsPanel(d: Deliverable): boolean {
  return !d.content_error && FILL_PANEL_TYPES.has(getPreviewTypeForDeliverable(d))
}

/** The preview box: fills the panel for a PDF or page; full screen fills the screen (7 Oct). */
function previewBodyClass(d: Deliverable, full: { isFullscreen: boolean; fallback: boolean }): string | undefined {
  if (!fillsPanel(d)) return undefined
  if (full.fallback) return 'fixed inset-0 z-[100] flex flex-col bg-background p-3'
  return full.isFullscreen ? 'flex flex-col bg-background p-3' : 'flex min-h-[50vh] flex-1 flex-col'
}

// ============= FALLBACK =============

function ContentUnavailable({
  message,
  downloadUrl,
  filename,
}: {
  message: string
  downloadUrl: string | null
  filename: string
}) {
  // F358: the authenticated download; a failed fetch says so (no unauthenticated fallback).
  const { download, downloading } = useApiFileDownload()
  const handleDownload = () => {
    if (downloadUrl) void download(downloadUrl, filename)
  }

  return (
    <div className="flex flex-col items-center justify-center gap-3 rounded-lg border border-dashed border-border/50 bg-muted/10 p-10 text-center">
      <FileWarning className="h-10 w-10 text-muted-foreground" />
      <p className="text-sm text-muted-foreground">{message}</p>
      {downloadUrl && (
        <Button variant="outline" size="sm" onClick={handleDownload} disabled={downloading}>
          {downloading ? (
            <Loader2 className="mr-2 h-4 w-4 animate-spin" />
          ) : (
            <Download className="mr-2 h-4 w-4" />
          )}
          Download
        </Button>
      )}
    </div>
  )
}

// ============= HEADER PIECES =============

function DeliverableMeta({ deliverable }: { deliverable: Deliverable }) {
  return (
    <div className="flex flex-wrap items-center gap-x-2 gap-y-1 text-xs text-muted-foreground">
      {deliverable.agent_name && (
        <>
          <span>{deliverable.agent_name}</span>
          <span>·</span>
        </>
      )}
      <span>
        {formatDistanceToNow(new Date(deliverable.created_at), {
          addSuffix: true,
        })}
      </span>
      <span>·</span>
      <span className="capitalize">{deliverable.artifact_type}</span>
    </div>
  )
}

function DeliverableSummary({ summary }: { summary: string }) {
  return (
    <div className="rounded-lg border border-border/50 bg-muted/10 p-4">
      <h3 className="mb-2 text-xs font-semibold uppercase tracking-wide text-muted-foreground">
        Summary
      </h3>
      <p className="text-sm text-foreground/90">{summary}</p>
    </div>
  )
}

// ============= MAIN COMPONENT =============

export function DeliverablePreview({
  deliverableId,
  open,
  onOpenChange,
}: DeliverablePreviewProps) {
  const router = useRouter()
  const { data, isLoading, isError } = useDeliverable(
    open ? deliverableId : null,
    true,
  )
  const [askingDelete, setAskingDelete] = useState(false)
  const { download, downloading } = useApiFileDownload()
  const bodyRef = useRef<HTMLDivElement>(null)
  const full = usePreviewFullscreen(bodyRef)

  const deliverable = data?.deliverable ?? null

  // Close on Escape — Radix Sheet handles this by default, but we guarantee it. An Escape that a question over the
  // panel already took (PRD-315 8.5) closes that question only.
  useEffect(() => {
    if (!open) return
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape' && !e.defaultPrevented) onOpenChange(false)
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [open, onOpenChange])

  // What the sheet shows, and what Download fetches: a text file's bytes, never its JSON content route (M49).
  const fileUrl = deliverable ? deliverableFileUrl(deliverable) : null
  const downloadUrl = deliverable ? deliverableDownloadUrl(deliverable) : null
  const filename = deliverable ? deliverableFilename(deliverable) : DEFAULT_FILENAME

  // F358: the authenticated download; a failed fetch shows the error toast.
  const handleDownload = useCallback(() => {
    if (downloadUrl) void download(downloadUrl, filename)
  }, [downloadUrl, filename, download])

  const handleOpenInCanvas = () => {
    if (!deliverable) return
    const path = encodeURIComponent(deliverable.file_path)
    router.push(`/deliverables/explorer?path=${path}`)
    onOpenChange(false)
  }

  return (
    <Sheet open={open} onOpenChange={onOpenChange}>
      <SheetContent
        side="right"
        className="flex w-full flex-col overflow-y-auto sm:max-w-2xl lg:max-w-3xl"
      >
        {isLoading && (
          <div className="flex h-full items-center justify-center">
            <Loader2 className="h-6 w-6 animate-spin text-muted-foreground" />
          </div>
        )}

        {isError && !isLoading && (
          <div className="flex h-full items-center justify-center">
            <p className="text-sm text-destructive">Failed to load deliverable</p>
          </div>
        )}

        {deliverable && !isLoading && (
          <div className="flex flex-1 flex-col gap-6">
            <SheetHeader className="space-y-3">
              <SheetTitle className="pr-8 text-left text-lg leading-tight">
                {deliverable.title}
              </SheetTitle>
              <DeliverableMeta deliverable={deliverable} />
              <DeliverableTags tags={deliverable.tags} />
              <DeliverablePreviewActions
                deliverable={deliverable}
                downloadUrl={downloadUrl}
                downloading={downloading}
                onDownload={handleDownload}
                onOpenInExplorer={handleOpenInCanvas}
                onDelete={() => setAskingDelete(true)}
                onFullscreen={fillsPanel(deliverable) ? full.enter : undefined}
              />
            </SheetHeader>

            {/* Content body — delegated to shared FilePreview */}
            <div ref={bodyRef} data-testid="deliverable-preview-body" className={previewBodyClass(deliverable, full)}>
              {full.isFullscreen && (
                <Button variant="outline" size="sm" className="mb-2 self-end" onClick={full.exit}>
                  <Minimize2 className="mr-2 h-4 w-4" />
                  Exit full screen
                </Button>
              )}
              {deliverable.content_error ? (
                <ContentUnavailable
                  message={`Unable to load content: ${deliverable.content_error}`}
                  downloadUrl={downloadUrl}
                  filename={filename}
                />
              ) : (
                <FilePreview
                  content={
                    typeof deliverable.content === 'string'
                      ? deliverable.content
                      : undefined
                  }
                  url={fileUrl ?? undefined}
                  previewType={getPreviewTypeForDeliverable(deliverable)}
                  filename={filename}
                  className="flex-1 rounded-lg border border-border/50"
                />
              )}
            </div>

            {deliverable.summary && <DeliverableSummary summary={deliverable.summary} />}
            <DeleteDeliverableQuestion
              deliverable={deliverable}
              open={askingDelete}
              onOpenChange={setAskingDelete}
              onDeleted={() => onOpenChange(false)}
            />
          </div>
        )}
      </SheetContent>
    </Sheet>
  )
}
