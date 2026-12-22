'use client'

/**
 * PRD-287 §4.4 — the model popup, opened from the closed field. Top to bottom: a band when the
 * model in use cannot run, then search, filters, a count, the models grouped by provider and a
 * footer. Picking a model hands its id and serving provider to the page and closes the popup.
 *
 * The kit's Dialog traps the focus and closes on Escape. Its body, with the data hooks, mounts
 * only while the popup is open, so a page with a field reads the catalogue only when asked, and a
 * closed popup forgets its search.
 */
import { AlertTriangle } from 'lucide-react'

import { Dialog, DialogContent, DialogDescription, DialogHeader, DialogTitle } from '@/components/ui/dialog'
import { POPUP_DESCRIPTIONS, POPUP_TITLE } from './model-copy'
import { ModelBrowserView } from './model-browser'
import type { CatalogModel, ModelPurpose, ModelValue } from './model-types'
import { useKeyPermission } from './use-key-permission'
import { useModelBrowser } from './use-model-browser'

export interface ModelPopupProps {
  open: boolean
  onOpenChange: (open: boolean) => void
  purpose: ModelPurpose
  /** The model the page holds now, marked "In use" in the list. */
  current: ModelValue | null
  /** Why the model in use cannot run, in the server's words; drawn as a band at the top. */
  problem?: string | null
  onPick: (model: CatalogModel) => void
}

function ProblemBand({ problem }: { problem: string }) {
  return (
    <div role="status" className="flex items-start gap-2 rounded-2xl border border-warning/30 bg-warning/10 p-3 text-sm" data-testid="model-popup-band">
      <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-warning" aria-hidden="true" />
      <span>{problem}</span>
    </div>
  )
}

type PopupBodyProps = Omit<ModelPopupProps, 'open' | 'onOpenChange'>

function PopupBody({ purpose, current, problem, onPick }: PopupBodyProps) {
  const browser = useModelBrowser(purpose, true)
  const permission = useKeyPermission()
  return (
    <>
      {problem && <ProblemBand problem={problem} />}
      <ModelBrowserView browser={browser} mode={{ kind: 'one', current, onPick }} permission={permission} />
    </>
  )
}

export function ModelPopup({ open, onOpenChange, purpose, current, problem = null, onPick }: ModelPopupProps) {
  const pick = (model: CatalogModel) => {
    onPick(model)
    onOpenChange(false)
  }
  return (
    <Dialog open={open} onOpenChange={onOpenChange}>
      <DialogContent size="md" className="rounded-2xl" data-testid="model-popup">
        <DialogHeader>
          <DialogTitle>{POPUP_TITLE}</DialogTitle>
          <DialogDescription>{POPUP_DESCRIPTIONS[purpose]}</DialogDescription>
        </DialogHeader>
        {open && <PopupBody purpose={purpose} current={current} problem={problem} onPick={pick} />}
      </DialogContent>
    </Dialog>
  )
}
