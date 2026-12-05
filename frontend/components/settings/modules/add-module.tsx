'use client'

/**
 * PRD-288 D24 — "Add a module": the Modules section's card "For the whole install", drawn for the install's
 * operator only (components/settings/shell/install-bodies.tsx). It opens the dialog that takes a module package
 * file (add-module-dialog.tsx).
 */
import { useState } from 'react'
import { Upload } from 'lucide-react'

import { Button } from '@/components/ui/button'
import { ADD_MODULE } from '@/lib/modules/labels'

import { AddModuleDialog } from './add-module-dialog'

export function AddModule() {
  const [open, setOpen] = useState(false)
  return (
    <>
      <Button size="sm" variant="outline" onClick={() => setOpen(true)}>
        <Upload className="mr-2 h-4 w-4" aria-hidden />
        {ADD_MODULE}
      </Button>
      <AddModuleDialog open={open} onClose={() => setOpen(false)} />
    </>
  )
}
