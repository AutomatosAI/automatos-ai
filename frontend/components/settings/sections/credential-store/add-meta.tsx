'use client'

/** PRD-293 US-407 — the add form's own rows: the type, the name, the environment, the description and the tags. */
import { SettingRow } from '@/components/settings/parts/setting-row'
import type { CredentialType } from '@/lib/api/credentials'

import {
  DESCRIPTION_LABEL, ENVIRONMENTS, ENVIRONMENT_LABEL, NAME_LABEL, TAGS_HELP, TAGS_LABEL, TYPE_LABEL, TYPE_PLACEHOLDER,
} from './copy'
import { SELECT_CLASS } from './credential-filters'
import { TextRow } from './field-row'
import type { useAddForm } from './use-add-form'

const WIDTH = 'w-[17rem] max-w-full'

export function AddMeta({ form, types }: { readonly form: ReturnType<typeof useAddForm>; readonly types: readonly CredentialType[] }) {
  const { values, set } = form
  return (
    <>
      <SettingRow
        label={`${TYPE_LABEL} *`} testId="credential-add-type"
        control={({ controlId }) => (
          <select id={controlId} value={values.typeId} onChange={(event) => form.chooseType(event.target.value)} className={`${SELECT_CLASS} ${WIDTH}`}>
            <option value="" disabled>{TYPE_PLACEHOLDER}</option>
            {types.map((type) => <option key={type.id} value={String(type.id)}>{type.display_name}</option>)}
          </select>
        )}
      />
      <TextRow label={`${NAME_LABEL} *`} value={values.name} onChange={(name) => set({ name })} readOnly={false} testId="credential-add-name" />
      <SettingRow
        label={ENVIRONMENT_LABEL} testId="credential-add-environment"
        control={({ controlId }) => (
          <select id={controlId} value={values.environment} onChange={(event) => set({ environment: event.target.value })} className={`${SELECT_CLASS} ${WIDTH}`}>
            {ENVIRONMENTS.map((env) => <option key={env.value} value={env.value}>{env.label}</option>)}
          </select>
        )}
      />
      <TextRow label={DESCRIPTION_LABEL} value={values.description} onChange={(description) => set({ description })} readOnly={false} testId="credential-add-description" />
      <TextRow label={TAGS_LABEL} help={TAGS_HELP} value={values.tags} onChange={(tags) => set({ tags })} readOnly={false} testId="credential-add-tags" />
    </>
  )
}
