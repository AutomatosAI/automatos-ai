'use client'

/**
 * PRD-300 §5.13 (US-215) — one part's fields in the editor, opened from its row: what a person can safely change by
 * hand. A tile: its label; a chart's kind; a figure's direction that is good; a table's rows shown, a list's items
 * shown and its status colours (./tone-fields.tsx, D22); a figure's target (./group-fields.tsx); and, for a source from a connected app, how often it refreshes, with
 * the line that says how many tiles share the source (changing it changes it for all of them). A heading's and a
 * paragraph's words. A section's title, and what is added inside it (./group-fields.tsx).
 *
 * A figure against its target has no unit or format to change here, as a figure has none: they are said to Auto.
 *
 * A tile's source is not changed here. The editor says what the tile shows, in the server's words for it (the
 * source's name and what it shows), and that what a tile shows or where it comes from is said to Auto, with the
 * button that opens the panel for that tile. Every change is one of Data's edits; a refusal is the list's to say.
 */
import { Info } from 'lucide-react'

import { Button } from '@/components/ui/button'
import { NativeSelect, type SelectOption } from '@/components/described-pages/edit/native-select'
import {
  CHART_KINDS,
  EVERY,
  GOOD_DIRECTIONS,
  HEADING_TEXT_MAX,
  LABEL_MAX,
  LIST_LIMIT,
  TABLE_LIMIT,
  TEXT_MAX,
  type ChartKind,
  type GoodDirection,
} from '@/lib/a2ui/limits'
import { isTile } from '@/lib/dashboards/document'
import { setChartKind, setFeedEvery, setGoodDirection, setLabel, setListLimit, setTableLimit, setText } from '@/lib/dashboards/edit'
import { isSection } from '@/lib/dashboards/section-edit'
import { everyWords } from '@/lib/dashboards/format'
import {
  CHART_KIND_FIELD,
  CHART_KIND_WORDS,
  EVERY_FIELD,
  GOOD_FIELD,
  GOOD_WORDS,
  LABEL_FIELD,
  LIST_LIMIT_FIELD,
  SAY_IT_TO_AUTO,
  SAY_IT_TO_AUTO_LINE,
  TABLE_LIMIT_FIELD,
  WHAT_IT_SHOWS,
  WORDS_FIELD,
  everyChoice,
  itemsChoice,
  rowsChoice,
  sharedBy,
} from '@/lib/dashboards/labels'
import type { FeedState, PageComponent, PageMessage } from '@/lib/dashboards/types'
import { isString } from '@/lib/described-pages/guards'

import { BAR_BUTTON } from '../open/bar-button'
import { sourceWhat } from '../tiles/source-line'
import { sharedSource } from './editor-model'
import { CommitText, Field, Segmented } from './field-controls'
import { SectionFields, TargetField } from './group-fields'
import { ToneFields } from './tone-fields'
import type { Edit } from './use-dashboard-editor'

/** How often a source may refresh, offered in the editor (seconds). The source's own value is offered too. */
const EVERY_CHOICES: readonly number[] = [300, 900, 1_800, 3_600, 21_600, 86_400]
/** How many rows a table may show, offered in the editor. */
const ROWS_CHOICES: readonly number[] = [5, 10, 20, 50]

export interface PartFieldsProps {
  readonly message: PageMessage
  readonly component: PageComponent
  /** The latest state of the tile's source, for what it shows; none for a part with no source. */
  readonly state: FeedState | undefined
  readonly apply: (edit: Edit) => void
  readonly onSayToAuto: (componentId: string) => void
}

function choicesWith(values: readonly number[], current: number, words: (value: number) => string): readonly SelectOption[] {
  const all = values.includes(current) ? values : [...values, current].sort((a, b) => a - b)
  return all.map((value) => ({ value: String(value), label: words(value) }))
}

function chartKindOf(component: PageComponent): ChartKind {
  return CHART_KINDS.find((kind) => kind === component.kind) ?? 'bar'
}

function goodOf(component: PageComponent): GoodDirection {
  return GOOD_DIRECTIONS.find((good) => good === component.good) ?? 'none'
}

function TileSettings({ message, component, state, apply }: Omit<PartFieldsProps, 'onSayToAuto'>) {
  const id = component.id
  const source = sharedSource(message, component, state)
  const limit = typeof component.limit === 'number' ? component.limit : TABLE_LIMIT.max
  const items = typeof component.limit === 'number' ? component.limit : LIST_LIMIT.max
  return (
    <>
      {component.component === 'Chart' && (
        <Segmented label={CHART_KIND_FIELD} value={chartKindOf(component)} choices={CHART_KIND_WORDS}
          onPick={(kind) => apply((doc) => setChartKind(doc, id, kind))} />
      )}
      {component.component === 'Stat' && (
        <Segmented label={GOOD_FIELD} value={goodOf(component)} choices={GOOD_WORDS}
          onPick={(good) => apply((doc) => setGoodDirection(doc, id, good))} />
      )}
      {component.component === 'Table' && (
        <Field label={TABLE_LIMIT_FIELD}>
          <NativeSelect label={TABLE_LIMIT_FIELD} value={String(limit)} options={choicesWith(ROWS_CHOICES, limit, rowsChoice)}
            onChange={(value) => apply((doc) => setTableLimit(doc, id, Number(value)))} />
        </Field>
      )}
      {component.component === 'List' && (
        <Field label={LIST_LIMIT_FIELD}>
          <NativeSelect label={LIST_LIMIT_FIELD} value={String(items)} options={choicesWith(ROWS_CHOICES, items, itemsChoice)}
            onChange={(value) => apply((doc) => setListLimit(doc, id, Number(value)))} />
        </Field>
      )}
      {component.component === 'List' && <ToneFields component={component} apply={apply} />}
      {component.component === 'Progress' && <TargetField component={component} apply={apply} />}
      {source !== null && (
        <Field label={EVERY_FIELD} under={source.what !== null && (
          <p className="mt-1 font-mono text-[10.5px] leading-normal text-muted-foreground" data-testid="shared-by">{sharedBy(source.tiles, source.what)}</p>
        )}>
          <NativeSelect label={EVERY_FIELD} value={String(source.every ?? EVERY.standard)}
            options={choicesWith(EVERY_CHOICES, source.every ?? EVERY.standard, (seconds) => everyChoice(everyWords(seconds)))}
            onChange={(value) => apply((doc) => setFeedEvery(doc, source.key, Number(value)))} />
        </Field>
      )}
    </>
  )
}

function WhatItShows({ component, state, onSayToAuto }: Pick<PartFieldsProps, 'component' | 'state' | 'onSayToAuto'>) {
  return (
    <div className="flex items-start gap-2.5 rounded-[10px] bg-secondary px-3 py-2.5 text-[13px]" data-testid="what-it-shows">
      <Info aria-hidden className="mt-0.5 h-4 w-4 flex-none text-muted-foreground" />
      <p className="min-w-0 flex-1">
        {state !== undefined && (
          <>
            <b className="font-semibold">{WHAT_IT_SHOWS}</b>{' '}
            <span className="font-mono text-[12px]">{sourceWhat(state.source)}</span>. {state.describe.shows}{' '}
          </>
        )}
        {SAY_IT_TO_AUTO_LINE}
      </p>
      <Button type="button" size="sm" variant="outline" className={BAR_BUTTON} onClick={() => onSayToAuto(component.id)}>
        {SAY_IT_TO_AUTO}
      </Button>
    </div>
  )
}

export function PartFields(props: PartFieldsProps) {
  const { component, apply } = props
  const id = component.id
  if (component.component === 'Heading' || component.component === 'Text') {
    const heading = component.component === 'Heading'
    const text = isString(component.text) ? component.text : ''
    return (
      <CommitText key={`${id}:${text}`} label={WORDS_FIELD} value={text} multiline={!heading}
        maxLength={heading ? HEADING_TEXT_MAX : TEXT_MAX} onCommit={(value) => apply((doc) => setText(doc, id, value))} />
    )
  }
  if (isSection(component)) return <SectionFields component={component} apply={apply} />
  if (!isTile(component)) return null
  const label = isString(component.label) ? component.label : ''
  return (
    <div className="flex flex-col gap-2.5" data-testid="part-fields">
      <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
        <CommitText key={`${id}:${label}`} label={LABEL_FIELD} value={label} maxLength={LABEL_MAX}
          onCommit={(value) => apply((doc) => setLabel(doc, id, value))} />
        <TileSettings {...props} />
      </div>
      <WhatItShows component={component} state={props.state} onSayToAuto={props.onSayToAuto} />
    </div>
  )
}
