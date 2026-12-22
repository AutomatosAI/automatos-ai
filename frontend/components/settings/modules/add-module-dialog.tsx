'use client'

/**
 * PRD-288 D24 — "Add a module": a system admin chooses a module package file, sees which module it is, and
 * adds it to the install (`PUT /api/modules/{id}/package`, useAddModulePackage). The dialog is built like
 * switch-on-dialog.tsx.
 *
 * The file is read and its shape checked in the browser (lib/modules/package-file.ts): a file off its shape
 * is refused here with one sentence and nothing is sent. The module id is the manifest's own. "Services
 * installed" shows only for a module with a service part, unticked until the admin ticks it. The server asks
 * for a fresh sign-in, checks the package and answers; a refusal (422: what to change; 409: added by another
 * request at the same moment) is shown here in the server's words, and the dialog stays open. On success it
 * closes and the list reloads. While a package is being sent the dialog cannot be closed (Cancel, Escape, a
 * click outside), so the answer is always shown.
 */
import { useId, useRef, useState } from 'react'
import { Upload } from 'lucide-react'

import { Button } from '@/components/ui/button'
import { Checkbox } from '@/components/ui/checkbox'
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle,
} from '@/components/ui/dialog'
import { Label } from '@/components/ui/label'
import { useAddModulePackage } from '@/hooks/use-modules'
import {
  ADD_MODULE,
  ADD_MODULE_CONFIRM,
  ADD_MODULE_LEAD,
  ADD_MODULE_SENDING,
  CHOOSE_ANOTHER_FILE,
  CHOOSE_PACKAGE_FILE,
  PACKAGE_FILE_ACCEPT,
  PACKAGE_NOT_SIGNED,
  SERVICES_INSTALLED,
  SERVICES_INSTALLED_HINT,
} from '@/lib/modules/labels'
import { packageBody, readPackageFile } from '@/lib/modules/package-file'
import type { ModulePackageFile, PackageFileRead } from '@/lib/modules/package-file'
import { packageRefusalMessage } from '@/lib/modules/package-refusal'

function ChosenPackage({ pkg }: { pkg: ModulePackageFile }) {
  return (
    <div className="space-y-1" data-testid="add-module-package">
      <p className="font-medium text-foreground">
        {pkg.name ?? pkg.moduleId} {pkg.version && <span className="text-xs text-muted-foreground">{pkg.version}</span>}
      </p>
      <p className="truncate font-mono text-xs text-muted-foreground">{pkg.moduleId}</p>
      {pkg.signature === null && <p className="text-xs text-muted-foreground">{PACKAGE_NOT_SIGNED}</p>}
    </div>
  )
}

function ServicesInstalled({ checked, onChange }: { checked: boolean; onChange: (next: boolean) => void }) {
  const boxId = useId()
  return (
    <div className="space-y-1">
      <div className="flex items-start gap-2">
        <Checkbox id={boxId} checked={checked} onCheckedChange={(next) => onChange(next === true)} className="mt-0.5" />
        <Label htmlFor={boxId} className="text-sm font-normal">
          {SERVICES_INSTALLED}
        </Label>
      </div>
      <p className="text-xs text-muted-foreground">{SERVICES_INSTALLED_HINT}</p>
    </div>
  )
}

function Refusal({ sentence, testId }: { sentence: string; testId: string }) {
  return (
    <p role="alert" className="text-sm text-destructive" data-testid={testId}>
      {sentence}
    </p>
  )
}

interface AddModuleDialogProps {
  readonly open: boolean
  readonly onClose: () => void
}

export function AddModuleDialog({ open, onClose }: AddModuleDialogProps) {
  const add = useAddModulePackage()
  const input = useRef<HTMLInputElement>(null)
  const [read, setRead] = useState<PackageFileRead | null>(null)
  const [servicesConfirmed, setServicesConfirmed] = useState(false)
  // mutationFn runs after a microtask, so `isLoading` is not set by the time a quick second press lands.
  const sending = useRef(false)
  const pkg = read?.ok ? read.pkg : null

  const close = () => {
    setRead(null)
    setServicesConfirmed(false)
    add.reset()
    onClose()
  }

  /** Cancel, Escape or a click outside: ignored while a package is being sent, so its answer is shown. */
  const requestClose = () => {
    if (sending.current || add.isLoading) return
    close()
  }

  const choose = async (file: File | undefined) => {
    if (input.current) input.current.value = ''
    if (!file) return
    add.reset()
    setServicesConfirmed(false)
    setRead(await readPackageFile(file))
  }

  const submit = async () => {
    if (!pkg || sending.current) return
    sending.current = true
    try {
      await add.mutateAsync({ moduleId: pkg.moduleId, body: packageBody(pkg, servicesConfirmed) })
      close()
    } catch {
      // the dialog shows the server's sentence (add.error) and stays open
    } finally {
      sending.current = false
    }
  }

  return (
    <Dialog open={open} onOpenChange={(next) => !next && requestClose()}>
      <DialogContent data-testid="add-module-dialog">
        <DialogHeader>
          <DialogTitle>{ADD_MODULE}</DialogTitle>
          <DialogDescription>{ADD_MODULE_LEAD}</DialogDescription>
        </DialogHeader>
        <div className="max-h-[50vh] space-y-4 overflow-y-auto">
          <div>
            <Button type="button" size="sm" variant="outline" disabled={add.isLoading} onClick={() => input.current?.click()}>
              <Upload className="mr-2 h-4 w-4" aria-hidden />
              {read ? CHOOSE_ANOTHER_FILE : CHOOSE_PACKAGE_FILE}
            </Button>
            <input
              ref={input}
              type="file"
              accept={PACKAGE_FILE_ACCEPT}
              className="hidden"
              data-testid="add-module-input"
              onChange={(event) => void choose(event.target.files?.[0])}
            />
          </div>
          {read && !read.ok && <Refusal sentence={read.reason} testId="add-module-file-refused" />}
          {pkg && <ChosenPackage pkg={pkg} />}
          {pkg?.hasServices && <ServicesInstalled checked={servicesConfirmed} onChange={setServicesConfirmed} />}
          {add.error ? <Refusal sentence={packageRefusalMessage(add.error)} testId="add-module-refusal" /> : null}
        </div>
        <DialogFooter>
          <Button variant="outline" onClick={requestClose} disabled={add.isLoading}>
            Cancel
          </Button>
          <Button onClick={() => void submit()} disabled={!pkg || add.isLoading}>
            {add.isLoading ? ADD_MODULE_SENDING : ADD_MODULE_CONFIRM}
          </Button>
        </DialogFooter>
      </DialogContent>
    </Dialog>
  )
}
