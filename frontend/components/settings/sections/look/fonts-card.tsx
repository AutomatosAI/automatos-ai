'use client'

/**
 * PRD-301 §4.6, §4.7 (US-302) — Fonts: body and headings from the list's text fonts, code from its mono fonts,
 * the heading weight from the weights the chosen heading font ships, and the heading case. A heading font that
 * does not ship the chosen weight moves it to the nearest one it does, and the card says so.
 */
import { SettingRow } from '@/components/settings/parts/setting-row'
import type { CardOpening } from '@/components/settings/parts/use-card-state'
import { SelectControl } from '@/components/settings/sections/auto/controls'
import type { ChoiceOption } from '@/components/settings/sections/auto/controls'
import { HEADING_CASES } from '@/lib/studio-look/contract'
import type { HeadingCase, HeadingWeight, StudioFont, StudioFonts } from '@/lib/studio-look/contract'
import { setFonts } from '@/lib/studio-look/draft'
import { CASE_LABELS, FONT_LABELS } from './copy'
import { GroupCard } from './group-card'
import { isGroupReadOnly, useLookEditor } from './look-editor'

const CASE_OPTIONS: readonly ChoiceOption[] = HEADING_CASES.map((value) => ({ value, label: CASE_LABELS[value] }))

function fontOptions(fonts: readonly StudioFont[], role: StudioFont['role']): readonly ChoiceOption[] {
  return fonts.filter((font) => font.role === role).map((font) => ({ value: font.id, label: font.name }))
}

function nameOf(fonts: readonly StudioFont[], id: string): string {
  return fonts.find((font) => font.id === id)?.name ?? id
}

interface FontRowProps {
  readonly role: 'body' | 'heading' | 'code'
  readonly readOnly: boolean
}

function FontRow({ role, readOnly }: FontRowProps) {
  const editor = useLookEditor()
  const { fonts } = editor.state
  const value = editor.draft.look.fonts[role]
  const pick = (id: string) => {
    if (role === 'heading') editor.pickHeading(id)
    else editor.update((now) => setFonts(now, { [role]: id } as Partial<StudioFonts>))
  }
  return (
    <SettingRow
      label={FONT_LABELS[role]} readOnly={readOnly} value={nameOf(fonts, value)} testId={`look-font-${role}`}
      control={(ids) => (
        <SelectControl ids={ids} options={fontOptions(fonts, role === 'code' ? 'mono' : 'text')} value={value} onChange={pick} />
      )}
    />
  )
}

function WeightRow({ readOnly }: { readonly readOnly: boolean }) {
  const editor = useLookEditor()
  const { fonts: look } = editor.draft.look
  const weights = editor.state.fonts.find((font) => font.id === look.heading)?.weights ?? [look.headingWeight]
  const options = weights.map((weight) => ({ value: String(weight), label: String(weight) }))
  return (
    <SettingRow
      label={FONT_LABELS.headingWeight} readOnly={readOnly} value={String(look.headingWeight)} testId="look-font-weight"
      control={(ids) => (
        <SelectControl
          ids={ids} options={options} value={String(look.headingWeight)}
          onChange={(next) => editor.update((now) => setFonts(now, { headingWeight: Number(next) as HeadingWeight }))}
        />
      )}
    >
      {editor.weightNote && <p role="status" className="m-0 text-[12.5px] text-muted-foreground" data-testid="look-weight-moved">{editor.weightNote}</p>}
    </SettingRow>
  )
}

export function FontsCard({ opening }: { readonly opening: CardOpening }) {
  const editor = useLookEditor()
  const readOnly = isGroupReadOnly(editor, 'fonts')
  const { fonts } = editor.draft.look
  return (
    <GroupCard group="fonts" opening={opening} summary={`${nameOf(editor.state.fonts, fonts.body)}, ${nameOf(editor.state.fonts, fonts.heading)}`}>
      <FontRow role="body" readOnly={readOnly} />
      <FontRow role="heading" readOnly={readOnly} />
      <WeightRow readOnly={readOnly} />
      <SettingRow
        label={FONT_LABELS.headingCase} readOnly={readOnly} value={CASE_LABELS[fonts.headingCase]} testId="look-font-case"
        control={(ids) => (
          <SelectControl
            ids={ids} options={CASE_OPTIONS} value={fonts.headingCase}
            onChange={(next) => editor.update((now) => setFonts(now, { headingCase: next as HeadingCase }))}
          />
        )}
      />
      <FontRow role="code" readOnly={readOnly} />
    </GroupCard>
  )
}
