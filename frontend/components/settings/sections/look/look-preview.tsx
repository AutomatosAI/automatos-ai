'use client'

/**
 * PRD-301 §4.7, D19 (US-303) — the live preview: Studio's real components under the draft, in a scoped region,
 * never pictures, so it cannot drift from the app. A card with an agent's name and its chips, a primary and an
 * outline button, a three-row table with status chips, a form row, and a question and its answer.
 *
 * The region carries the `studio` class (and `dark` for the Dark tone), so Studio's tokens resolve inside it, then
 * the draft's own variables and attributes on top (`studioLookVars`, `studioLookAttributes`). Its type is painted with
 * the web's own families (`STUDIO_WEB_FONTS`, which next/font can reach), not the server's list. Its Light/Dark switch
 * is the Colours card's (`useEditingTone`): the tone edited is the tone shown; the page around it keeps the person's own.
 */
import { useId, useMemo } from 'react'
import type { CSSProperties } from 'react'

import { SideCard } from '@/components/settings/parts/section-frame'
import { Choice } from '@/components/settings/sections/auto/controls'
import { Badge } from '@/components/ui/badge'
import { Button } from '@/components/ui/button'
import { Card } from '@/components/ui/card'
import { Input } from '@/components/ui/input'
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from '@/components/ui/table'
import { STUDIO_TONES } from '@/lib/studio-look/contract'
import type { StudioTone } from '@/lib/studio-look/contract'
import { STUDIO_WEB_FONTS } from '@/lib/studio-look/fonts'
import { studioLookAttributes, studioLookVars } from '@/lib/studio-look/paint'
import { STUDIO_HTML_CLASS } from '@/lib/ui-style'
import { cn } from '@/lib/utils'
import { PREVIEW_SAMPLE, PREVIEW_TITLE, PREVIEW_TONE, TONE_LABELS } from './copy'
import { useEditingTone } from './editing-tone'
import { useLookEditor } from './look-editor'

/** The tone class Studio's dark tokens hang off (`.studio.dark` in globals.css). */
const DARK_CLASS = 'dark'
const TONE_OPTIONS = STUDIO_TONES.map((tone) => ({ value: tone, label: TONE_LABELS[tone] }))

function AgentSample() {
  return (
    <Card className="flex flex-col gap-2 p-4">
      <h3 data-studio-serif="" className="m-0 text-base">{PREVIEW_SAMPLE.agent}</h3>
      <p className="m-0 text-sm text-muted-foreground">{PREVIEW_SAMPLE.agentLine}</p>
      <div className="flex gap-1.5">
        {PREVIEW_SAMPLE.chips.map((chip) => <Badge key={chip} variant="secondary">{chip}</Badge>)}
      </div>
      <div className="flex gap-2 pt-1">
        <Button type="button" size="sm" tabIndex={-1}>{PREVIEW_SAMPLE.primary}</Button>
        <Button type="button" size="sm" variant="outline" tabIndex={-1}>{PREVIEW_SAMPLE.outline}</Button>
      </div>
    </Card>
  )
}

function TableSample() {
  return (
    <Table>
      <TableHeader>
        <TableRow>{PREVIEW_SAMPLE.tableHeads.map((head) => <TableHead key={head}>{head}</TableHead>)}</TableRow>
      </TableHeader>
      <TableBody>
        {PREVIEW_SAMPLE.rows.map((row) => (
          <TableRow key={row.task}>
            <TableCell>{row.task}</TableCell>
            <TableCell><Badge variant={row.variant}>{row.status}</Badge></TableCell>
          </TableRow>
        ))}
      </TableBody>
    </Table>
  )
}

function FormAndChatSample() {
  return (
    <>
      <label className="flex flex-col gap-1.5 text-sm font-medium">
        {PREVIEW_SAMPLE.inputLabel}
        <Input readOnly tabIndex={-1} value={PREVIEW_SAMPLE.inputValue} />
      </label>
      <div className="flex flex-col gap-2 text-sm">
        <p className="m-0 self-end rounded-lg bg-primary px-3 py-2 text-primary-foreground">{PREVIEW_SAMPLE.question}</p>
        <p className="m-0 self-start rounded-lg bg-secondary px-3 py-2 text-secondary-foreground">{PREVIEW_SAMPLE.answer}</p>
      </div>
    </>
  )
}

interface ToneRowProps {
  readonly tone: StudioTone
  readonly onTone: (tone: StudioTone) => void
}

/** The tone shown, on one line: a setting's row would put its switch under the name in this narrow column. */
function ToneRow({ tone, onTone }: ToneRowProps) {
  const baseId = useId()
  const ids = { controlId: `${baseId}-control`, labelId: `${baseId}-label`, helpId: undefined, disabled: false }
  return (
    <div className="flex flex-wrap items-center justify-between gap-x-3 gap-y-2" data-testid="look-preview-tone">
      <span id={ids.labelId} className="text-sm font-medium text-foreground">{PREVIEW_TONE}</span>
      <Choice ids={ids} options={TONE_OPTIONS} value={tone} onChange={(next) => onTone(next as StudioTone)} />
    </div>
  )
}

export function LookPreview() {
  const { draft } = useLookEditor()
  const { tone, setTone } = useEditingTone()
  const style = useMemo(() => studioLookVars(draft.look, tone, STUDIO_WEB_FONTS) as CSSProperties, [draft.look, tone])
  const attributes = useMemo(() => studioLookAttributes(draft.look), [draft.look])
  return (
    <SideCard title={PREVIEW_TITLE} testId="look-preview">
      <ToneRow tone={tone} onTone={setTone} />
      <div
        {...attributes}
        data-look-heading-case={draft.look.fonts.headingCase}
        data-look-preview="" data-testid="look-preview-region" data-tone={tone} aria-hidden="true" style={style}
        className={cn(STUDIO_HTML_CLASS, tone === 'dark' && DARK_CLASS, 'flex flex-col gap-3 rounded-lg bg-background p-3 text-foreground')}
      >
        <AgentSample />
        <TableSample />
        <FormAndChatSample />
      </div>
    </SideCard>
  )
}
