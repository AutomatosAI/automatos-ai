'use client'

/**
 * PRD-291 §4.3, US-103, US-108 — "About this agent": Agent name (required), Job title, Description, Category
 * and Tags, moved from the Configure popup's General tab. Each field writes the page's settings form through
 * `setField` (`useSettingsDraft`); the page's Save sends them. A viewer reads them as text.
 */
import { Input } from '@/components/ui/input'
import { Textarea } from '@/components/ui/textarea'
import { NAME_REQUIRED, useSettingsDraft } from '../../draft/settings-draft'
import type { SettingsField } from '../../draft/settings-draft'
import { CategoryPicker, CategoryText } from './category-picker'
import { READABLE_CLASS, TabPair } from '../../tab-layout'
import { ReadOnlyValue, SECTION_HEADING } from '../../tab-parts'
import { FieldLabel, FieldMessage } from './field-parts'
import * as copy from './general-copy'
import { TagsField, TagsText } from './tags-field'

const IDS = {
  name: 'agent-general-name',
  nameError: 'agent-general-name-error',
  jobTitle: 'agent-general-job-title',
  jobTitleHelp: 'agent-general-job-title-help',
  description: 'agent-general-description',
  category: 'agent-general-category-label',
  tags: 'agent-general-tags',
  tagsHelp: 'agent-general-tags-help',
} as const

/** Name beside Job title, and Category beside Tags: side by side when the main column has room for both. */
const IDENTITY_PAIR_ID = 'agent-general-identity-pair'
const FILING_PAIR_ID = 'agent-general-filing-pair'

function AboutReadOnly() {
  const { form } = useSettingsDraft()
  return (
    <>
      <TabPair of="field" testId={IDENTITY_PAIR_ID}>
        <ReadOnlyValue label={copy.NAME_LABEL} value={form.name} />
        <ReadOnlyValue label={copy.JOB_TITLE_LABEL} value={form.job_title} />
      </TabPair>
      <ReadOnlyValue label={copy.DESCRIPTION_LABEL} value={form.description} />
      <TabPair of="field" testId={FILING_PAIR_ID}>
        <ReadOnlyValue label={copy.CATEGORY_LABEL}>
          <CategoryText value={form.agent_type} />
        </ReadOnlyValue>
        <ReadOnlyValue label={copy.TAGS_LABEL}>
          {form.tags.length > 0 ? <TagsText tags={form.tags} /> : copy.NOT_SET}
        </ReadOnlyValue>
      </TabPair>
    </>
  )
}

function AboutEditable() {
  const { form, setField, dirtyFields } = useSettingsDraft()
  const changed = (field: SettingsField) => dirtyFields.includes(field)
  const nameBlank = !form.name.trim()
  return (
    <>
      <TabPair of="field" testId={IDENTITY_PAIR_ID}>
        <div className="flex flex-col gap-2">
          <FieldLabel
            htmlFor={IDS.name}
            changed={changed('name')}
            hint={(
              <span className="text-xs text-muted-foreground">
                <span className="text-destructive" aria-hidden="true">* </span>{copy.NAME_REQUIRED_HINT}
              </span>
            )}
          >
            {copy.NAME_LABEL}
          </FieldLabel>
          <Input
            id={IDS.name}
            value={form.name}
            required
            aria-invalid={nameBlank}
            aria-describedby={nameBlank ? IDS.nameError : undefined}
            placeholder={copy.NAME_PLACEHOLDER}
            onChange={(event) => setField('name', event.target.value)}
          />
          {nameBlank && <FieldMessage id={IDS.nameError}>{NAME_REQUIRED}</FieldMessage>}
        </div>
        <div className="flex flex-col gap-2">
          <FieldLabel htmlFor={IDS.jobTitle} changed={changed('job_title')}>{copy.JOB_TITLE_LABEL}</FieldLabel>
          <Input
            id={IDS.jobTitle}
            value={form.job_title}
            maxLength={copy.JOB_TITLE_MAX}
            aria-describedby={IDS.jobTitleHelp}
            placeholder={copy.JOB_TITLE_PLACEHOLDER}
            onChange={(event) => setField('job_title', event.target.value)}
          />
          <p id={IDS.jobTitleHelp} className={`text-xs text-muted-foreground ${READABLE_CLASS}`}>{copy.JOB_TITLE_HELP}</p>
        </div>
      </TabPair>
      <div className="flex flex-col gap-2">
        <FieldLabel htmlFor={IDS.description} changed={changed('description')}>{copy.DESCRIPTION_LABEL}</FieldLabel>
        <Textarea
          id={IDS.description}
          className={READABLE_CLASS}
          value={form.description}
          rows={copy.DESCRIPTION_ROWS}
          placeholder={copy.DESCRIPTION_PLACEHOLDER}
          onChange={(event) => setField('description', event.target.value)}
        />
      </div>
      <TabPair of="field" testId={FILING_PAIR_ID}>
        <div className="flex flex-col gap-2">
          <FieldLabel id={IDS.category} changed={changed('agent_type')}>{copy.CATEGORY_LABEL}</FieldLabel>
          <CategoryPicker value={form.agent_type} labelId={IDS.category} onChange={(value) => setField('agent_type', value)} />
        </div>
        <div className="flex flex-col gap-2">
          <FieldLabel htmlFor={IDS.tags} changed={changed('tags')}>{copy.TAGS_LABEL}</FieldLabel>
          <TagsField id={IDS.tags} describedBy={IDS.tagsHelp} tags={form.tags} onChange={(tags) => setField('tags', tags)} />
          <p id={IDS.tagsHelp} className={`text-xs text-muted-foreground ${READABLE_CLASS}`}>{copy.TAGS_HELP}</p>
        </div>
      </TabPair>
    </>
  )
}

export function AboutFields({ canEdit }: { canEdit: boolean }) {
  return (
    <section className="flex flex-col gap-5" aria-labelledby="agent-general-about">
      <h2 id="agent-general-about" className={SECTION_HEADING}>{copy.ABOUT_HEADING}</h2>
      {canEdit ? <AboutEditable /> : <AboutReadOnly />}
    </section>
  )
}
