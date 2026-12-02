'use client'

/**
 * PRD-288 Wave 1 (US-106) — "Ask for it", for a module this workspace is not allowed (§4.5): a small
 * dialog with who to contact (the install's `MODULES_CONTACT`, the row's `contact`), or a plain
 * sentence when the install names nobody. Nothing is sent anywhere.
 */
import { useState } from 'react'

import { Button } from '@/components/ui/button'
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle,
} from '@/components/ui/dialog'
import {
  ASK_CONTACT_LEAD,
  ASK_FOR_IT,
  ASK_NOTHING_SENT,
  ASK_NO_CONTACT,
  ASK_TITLE,
} from '@/lib/modules/labels'
import type { ModuleRow } from '@/lib/modules/types'

export function AskForIt({ row }: { row: ModuleRow }) {
  const [open, setOpen] = useState(false)
  const contact = row.contact?.trim() || null

  return (
    <>
      <Button size="sm" variant="outline" onClick={() => setOpen(true)}>
        {ASK_FOR_IT}
      </Button>
      <Dialog open={open} onOpenChange={setOpen}>
        <DialogContent className="sm:max-w-sm" data-testid="module-ask-dialog">
          <DialogHeader>
            <DialogTitle>{ASK_TITLE}</DialogTitle>
            <DialogDescription>{row.name}</DialogDescription>
          </DialogHeader>
          {contact ? (
            <div className="space-y-1">
              <p className="text-sm text-muted-foreground">{ASK_CONTACT_LEAD}</p>
              <p className="break-words font-medium text-foreground" data-testid="module-contact">
                {contact}
              </p>
            </div>
          ) : (
            <p className="text-sm text-muted-foreground">{ASK_NO_CONTACT}</p>
          )}
          <p className="text-xs text-muted-foreground">{ASK_NOTHING_SENT}</p>
          <DialogFooter>
            <Button onClick={() => setOpen(false)}>Close</Button>
          </DialogFooter>
        </DialogContent>
      </Dialog>
    </>
  )
}
