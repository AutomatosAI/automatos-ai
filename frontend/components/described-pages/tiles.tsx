'use client'

/**
 * PRD-288 §11.4 — `Tiles`: one count for each tile, how many records of its type match its `where`
 * (`GET /records/{type}/count`). A count that cannot be read, or of a type the caller may not read, shows
 * a dash: never a made-up 0. The count and the label are separate elements, with a space between them.
 */
import { Card } from '@/components/ui/card'
import { useModuleRecordCount } from '@/hooks/use-module-records'
import { NO_VALUE } from '@/lib/described-pages/labels'
import type { ComponentOf, TileSpec } from '@/lib/described-pages/types'
import { typeOf } from '@/lib/described-pages/values'

import { useDescribedPage } from './scope'

const COUNT_LOADING = '…'

function Tile({ componentId, index, tile }: { componentId: string; index: number; tile: TileSpec }) {
  const { moduleId, records } = useDescribedPage()
  const type = records === null ? undefined : typeOf(records, tile.type)
  const readable = type !== undefined && type.can_read
  const count = useModuleRecordCount(moduleId, tile.type, tile.where, readable)
  const shown = !readable || count.isError ? NO_VALUE : count.data === undefined ? COUNT_LOADING : String(count.data)
  return (
    <Card data-testid={`dp-tile-${componentId}-${index}`} className="space-y-1 p-4">
      <span className="block text-2xl font-semibold tabular-nums text-foreground">{shown}</span>{' '}
      <span className="block text-sm text-muted-foreground">{tile.label}</span>
    </Card>
  )
}

export function Tiles({ component }: { component: ComponentOf<'Tiles'> }) {
  return (
    <div className="grid grid-cols-2 gap-4 md:grid-cols-4">
      {component.tiles.map((tile, index) => (
        <Tile key={index} componentId={component.id} index={index} tile={tile} />
      ))}
    </div>
  )
}
