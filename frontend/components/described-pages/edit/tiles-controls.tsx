'use client'

/**
 * PRD-288 Wave 3 (§11.7) — what a manager changes on a `Tiles`: each tile's label, the record type
 * it counts, and one optional "only where <field> is <value>"; add and remove (1 to 8 tiles).
 */
import { Button } from '@/components/ui/button'
import { Input } from '@/components/ui/input'
import { MAX_TILE_LABEL_LENGTH } from '@/lib/described-pages/edit/caps'
import { addTile, canAddTile, canRemoveTile, changeTile, removeTile } from '@/lib/described-pages/edit/document-edits'
import {
  ADD_TILE,
  REMOVE_TILE,
  TILE_ANY_FIELD,
  TILE_ANY_VALUE,
  TILE_IS,
  TILE_LABEL,
  TILE_ONLY_WHERE,
  TILE_TYPE,
  tileTitle,
} from '@/lib/described-pages/edit/labels'
import type { PageComponent, RecordTypeView, TileSpec } from '@/lib/described-pages/types'

import type { ApplyEdit } from './edit-types'
import { NativeSelect, type SelectOption } from './native-select'

type TilesComponent = Extract<PageComponent, { readonly component: 'Tiles' }>

const NO_FIELD = ''
const FILTER_TYPES: ReadonlySet<string> = new Set(['choice', 'boolean'])
const BOOLEAN_VALUES: readonly string[] = ['true', 'false']

function whereOf(tile: TileSpec): { readonly field: string; readonly value: string } {
  const entry = Object.entries(tile.where ?? {})[0]
  return entry ? { field: entry[0], value: String(entry[1]) } : { field: NO_FIELD, value: '' }
}

function valuesOf(type: RecordTypeView | undefined, field: string): readonly string[] {
  const found = type?.fields.find((candidate) => candidate.name === field)
  if (!found) return []
  return found.type === 'boolean' ? BOOLEAN_VALUES : found.choices
}

function withWhere(tile: TileSpec, field: string, value: string, types: readonly RecordTypeView[]): TileSpec {
  if (field === NO_FIELD || value === '') return { label: tile.label, type: tile.type }
  const isBoolean = types.find((t) => t.name === tile.type)?.fields.find((f) => f.name === field)?.type === 'boolean'
  return { ...tile, where: { [field]: isBoolean ? value === 'true' : value } }
}

interface TileRowProps {
  readonly list: TilesComponent
  readonly tile: TileSpec
  readonly index: number
  readonly types: readonly RecordTypeView[]
  readonly apply: ApplyEdit
}

function TileWhere({ list, tile, index, types, apply }: TileRowProps) {
  const type = types.find((t) => t.name === tile.type)
  const { field, value } = whereOf(tile)
  const fieldOptions: SelectOption[] = [
    { value: NO_FIELD, label: TILE_ANY_FIELD },
    ...(type?.fields ?? []).filter((f) => FILTER_TYPES.has(f.type) && (!f.sensitive || f.name === field)).map((f) => ({ value: f.name, label: f.label })),
  ]
  const valueOptions: SelectOption[] = [
    { value: '', label: TILE_ANY_VALUE },
    ...valuesOf(type, field).map((v) => ({ value: v, label: v })),
  ]
  const edit = (nextField: string, nextValue: string) =>
    apply((doc) => changeTile(doc, list.id, index, withWhere(tile, nextField, nextValue, types)))
  return (
    <div className="flex flex-wrap items-center gap-2">
      <span className="text-xs text-muted-foreground">{TILE_ONLY_WHERE}</span>
      <NativeSelect label={`${TILE_ONLY_WHERE} field`} value={field} options={fieldOptions} className="w-40"
        onChange={(next) => edit(next, '')} />
      {field !== NO_FIELD && (
        <>
          <span className="text-xs text-muted-foreground">{TILE_IS}</span>
          <NativeSelect label={`${TILE_ONLY_WHERE} value`} value={value} options={valueOptions} className="w-40"
            onChange={(next) => edit(field, next)} />
        </>
      )}
    </div>
  )
}

function TileRow(props: TileRowProps & { readonly total: number }) {
  const { list, tile, index, types, apply, total } = props
  return (
    <li className="space-y-2 rounded-md border border-border p-2" data-testid={`tile-row-${list.id}-${index}`}>
      <div className="flex items-center justify-between gap-2">
        <span className="text-xs text-muted-foreground">{tileTitle(index, total)}</span>
        <Button size="sm" variant="ghost" disabled={!canRemoveTile(list.tiles)}
          onClick={() => apply((doc) => removeTile(doc, list.id, index))}>
          {REMOVE_TILE}
        </Button>
      </div>
      <Input aria-label={TILE_LABEL} value={tile.label} maxLength={MAX_TILE_LABEL_LENGTH}
        onChange={(event) => apply((doc) => changeTile(doc, list.id, index, { ...tile, label: event.target.value }))} />
      <NativeSelect label={TILE_TYPE} value={tile.type}
        options={types.map((t) => ({ value: t.name, label: t.label }))}
        onChange={(next) => apply((doc) => changeTile(doc, list.id, index, { label: tile.label, type: next }))} />
      <TileWhere {...props} />
    </li>
  )
}

interface TilesControlsProps {
  readonly tiles: TilesComponent
  readonly types: readonly RecordTypeView[]
  readonly apply: ApplyEdit
}

export function TilesControls({ tiles, types, apply }: TilesControlsProps) {
  const first = types[0]
  return (
    <div className="space-y-2">
      <ul className="space-y-2">
        {tiles.tiles.map((tile, index) => (
          <TileRow key={index} list={tiles} tile={tile} index={index} types={types} apply={apply}
            total={tiles.tiles.length} />
        ))}
      </ul>
      <Button size="sm" variant="outline" disabled={!first || !canAddTile(tiles.tiles)}
        onClick={() => first && apply((doc) => addTile(doc, tiles.id, { label: first.label, type: first.name }))}>
        {ADD_TILE}
      </Button>
    </div>
  )
}
