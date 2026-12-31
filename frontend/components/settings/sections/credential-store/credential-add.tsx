'use client'

/**
 * PRD-293 US-407 — "Add a credential", opened in place (`?open=new`): choose the type, name it, fill in the
 * type's fields and create it. Creating is its own request, so it takes no part in the section's Save. When the
 * integration platform needs the person to finish an install, the address is shown with Copy and Open instead of
 * moving on; otherwise the new credential opens.
 */
import { useState } from 'react'
import Link from 'next/link'
import { useRouter } from 'next/navigation'

import { AwsAmplifySetupSection } from '@/components/onboarding/aws-amplify-setup-section'
import { Button } from '@/components/ui/button'
import { PART_BUTTON } from '@/components/shared/fold/chips'
import { RefusedLine } from '@/components/settings/parts/save-status'
import { SettingsCard } from '@/components/shared/fold/settings-card'
import type { Credential, CredentialType } from '@/lib/api/credentials'
import { useRequireFreshStepUp } from '@/lib/theme-host/api'

import { AddFields } from './add-fields'
import { BackLink } from './back-link'
import { BridgeNoteView } from './bridge-note'
import { ADD_LINE, ADD_TITLE, CREATE, CREATING, DONE, NO_TYPES, RETRY, TYPES_FAILED } from './copy'
import { bridgeNoteOf, type BridgeNote } from './credential-commands'
import { AddMeta, addableTypesOf } from './add-meta'
import { openCredentialHref } from './credential-list-row'
import { ExternalSourceFields, SourceKindSelector } from './external-source-fields'
import { useAddForm } from './use-add-form'
import { useCredentialTypes, useRefreshCredentials } from './use-credentials'

const POPUP_FEATURES = 'width=600,height=720,menubar=no,toolbar=no,location=no'
const POPUP_NAME = 'credential-install'

function AddForm({
  types,
  initialTypeName,
}: {
  readonly types: readonly CredentialType[]
  readonly initialTypeName?: string | null
}) {
  useRequireFreshStepUp(true)
  const router = useRouter()
  const refresh = useRefreshCredentials()
  const [done, setDone] = useState<{ readonly saved: Credential; readonly note: BridgeNote } | null>(null)
  const form = useAddForm(types, (saved) => {
    void refresh()
    const note = bridgeNoteOf(saved)
    if (!note) { router.replace(openCredentialHref(saved.id)); return }
    if (note.installUrl) window.open(note.installUrl, POPUP_NAME, POPUP_FEATURES)
    setDone({ saved, note })
  }, initialTypeName)
  if (done) {
    return (
      <>
        <BridgeNoteView note={done.note} />
        <Button asChild className={PART_BUTTON}><Link href={openCredentialHref(done.saved.id)}>{DONE}</Link></Button>
      </>
    )
  }
  return (
    <form onSubmit={(event) => { event.preventDefault(); void form.create() }} className="flex flex-col gap-4" data-testid="credential-add-form">
      <SettingsCard alwaysOpen title={ADD_TITLE} description={ADD_LINE} testId="credential-add">
        <AddMeta form={form} types={types} />
        {form.type?.name === 'aws_amplify_hosting' && <AwsAmplifySetupSection />}
        <SourceKindSelector value={form.values.sourceKind} onChange={(sourceKind) => form.set({ sourceKind })} />
        {form.type && form.values.sourceKind === 'internal_encrypted' && (
          <AddFields type={form.type} data={form.values.data} onChange={form.setField} />
        )}
        {form.values.sourceKind !== 'internal_encrypted' && (
          <ExternalSourceFields
            sourceKind={form.values.sourceKind}
            type={form.type}
            external={form.values.external}
            plainData={form.values.data}
            onChangeExternal={form.setExternal}
            onChangePlain={(name, val) => form.setField(name, val)}
          />
        )}
      </SettingsCard>
      <RefusedLine save={form.save} />
      <div><Button type="submit" className={PART_BUTTON} disabled={form.save.phase === 'saving'}>{form.save.phase === 'saving' ? CREATING : CREATE}</Button></div>
    </form>
  )
}

export function CredentialAdd({ initialTypeName }: { readonly initialTypeName?: string | null }) {
  const types = useCredentialTypes()
  const addable = types.data ? addableTypesOf(types.data) : null
  return (
    <div className="flex flex-col gap-4" data-testid="credential-add-open">
      <BackLink />
      {types.data && addable && (addable.length === 0
        ? <p role="status" className="m-0 text-[13px] text-muted-foreground">{NO_TYPES}</p>
        : <AddForm types={types.data} initialTypeName={initialTypeName} />)}
      {types.isError && !types.data && (
        <div role="alert" className="flex flex-col items-start gap-2" data-testid="credential-types-failed">
          <p className="m-0 text-[13px] text-foreground">{TYPES_FAILED}</p>
          <Button type="button" variant="outline" className={PART_BUTTON} onClick={() => { void types.refetch() }}>{RETRY}</Button>
        </div>
      )}
    </div>
  )
}
