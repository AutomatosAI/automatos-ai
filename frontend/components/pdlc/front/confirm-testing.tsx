'use client'

import { useCallback, useState } from 'react'

import { ErrorNote, LoadFailedNote, LoadingState } from '@/components/shared'
import { Button } from '@/components/ui/button'
import { detectPdlcApp, updatePdlcApp, type PdlcApp, type PdlcAppUpdate } from '@/lib/api/pdlc'
import { errorText, type ErrorText } from '@/lib/error-text'
import { detectedAppBody } from '../pdlc-app-editor'
import { howTested } from './connect-found'
import { FRONT_BUTTON } from './front-parts'
import { downloadsPackages, needsMirror, type Found } from './use-connect'
import { useLoaded } from './use-loaded'

/** What saving sends: how the app is tested, as we found it. Its name and branch stay what they are. */
function testingFields(app: PdlcApp, found: Found): PdlcAppUpdate {
  const { name: _name, repository: _repository, folder: _folder, default_branch: _branch, ...fields } = detectedAppBody(found.detected, app.name, true)
  return downloadsPackages(found) ? { ...fields, allow_public_registries: true } : fields
}

function Confirm({ app, onConfirmed, onEdit }: { readonly app: PdlcApp; readonly onConfirmed: (runnable: boolean) => void; readonly onEdit: () => void }) {
  const load = useCallback(async (): Promise<Found> => ({
    name: app.name,
    detected: await detectPdlcApp({ repository: app.repository, branch: app.default_branch, folder: app.folder }),
    policy: null,
  }), [app])
  const { data: found, error, loading, reload } = useLoaded(load, 'We could not look at this app on GitHub.')
  const [saving, setSaving] = useState(false)
  const [saveError, setSaveError] = useState<ErrorText | null>(null)
  const usable = found !== null && Boolean(found.detected.check_command)

  const confirm = async () => {
    if (!found) return
    setSaving(true)
    setSaveError(null)
    try {
      await updatePdlcApp(app.id, testingFields(app, found))
      onConfirmed(!needsMirror(found))
    } catch (err) {
      setSaveError(errorText(err, 'This was not saved.'))
      setSaving(false)
    }
  }

  return (
    <>
      {!found && loading && <LoadingState variant="inline" className="justify-start" label={`Looking at ${app.name}`} />}
      <LoadFailedNote error={error} loading={loading} onRetry={() => void reload()} />
      {found && <p>{howTested(found, true)}</p>}
      <ErrorNote error={saveError} className="text-sm" />
      <div className="flex flex-wrap gap-2.5">
        {usable && <Button type="button" className={FRONT_BUTTON} disabled={saving} onClick={() => void confirm()}>{saving ? 'Saving…' : 'Yes, test it that way'}</Button>}
        {(found || error) && <Button type="button" variant="outline" className={FRONT_BUTTON} disabled={saving} onClick={onEdit}>Fill it in yourself</Button>}
      </div>
    </>
  )
}

export interface ConfirmTestingProps {
  readonly app: PdlcApp
  readonly canManage: boolean
  /** Saved. `runnable`: nothing else is missing, so a first check can run now. */
  readonly onConfirmed: (runnable: boolean) => void
  /** Opens the full form. */
  readonly onEdit: () => void
}

/** An app whose testing nobody with the right to has confirmed: an admin does it here in one press. */
export function ConfirmTesting({ app, canManage, onConfirmed, onEdit }: ConfirmTestingProps) {
  const [asked, setAsked] = useState(false)
  if (app.check_command) return null
  return (
    <section aria-label="How it is tested" className="flex flex-col gap-3.5 rounded-[10px] border border-warning/50 bg-warning/10 p-5 sm:p-6">
      <p>
        Nobody has confirmed how {app.name} is tested yet, so its changes can&apos;t be checked.
        {!canManage && ' Ask a workspace admin to open this page and confirm it.'}
      </p>
      {canManage && !asked && <Button type="button" className={`${FRONT_BUTTON} self-start`} onClick={() => setAsked(true)}>See how it would be tested</Button>}
      {canManage && asked && <Confirm app={app} onConfirmed={onConfirmed} onEdit={onEdit} />}
    </section>
  )
}
