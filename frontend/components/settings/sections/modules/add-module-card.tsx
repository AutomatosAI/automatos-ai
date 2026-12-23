'use client'

/**
 * PRD-293 §4.1, §4.2 ("Add a module" is its install card), PRD-288 D24 — the operator's card "For the whole
 * install": one row whose button opens the dialog that takes a module package file (add-module-dialog.tsx). The
 * section draws it for the operator only; a package reaches every workspace, not this one.
 */
import { useState } from 'react'
import { Upload } from 'lucide-react'

import { OUTLINE_BUTTON } from '@/components/settings/parts/chips'
import { SettingRow } from '@/components/settings/parts/setting-row'
import { InstallCard } from '@/components/settings/parts/settings-card'
import { AddModuleDialog } from '@/components/settings/modules/add-module-dialog'
import { Button } from '@/components/ui/button'
import { ADD_MODULE } from '@/lib/modules/labels'

import { ADD_MODULE_ROW_HELP, INSTALL_CARD_LINE } from './copy'

export function AddModuleCard() {
  const [open, setOpen] = useState(false)
  return (
    <InstallCard alwaysOpen title={ADD_MODULE} description={INSTALL_CARD_LINE} testId="modules-install-card">
      <SettingRow
        label={ADD_MODULE}
        help={ADD_MODULE_ROW_HELP}
        control={
          <Button type="button" variant="outline" className={OUTLINE_BUTTON} onClick={() => setOpen(true)}>
            <Upload className="mr-1.5 h-4 w-4" aria-hidden="true" />
            {ADD_MODULE}
          </Button>
        }
      />
      <AddModuleDialog open={open} onClose={() => setOpen(false)} />
    </InstallCard>
  )
}
