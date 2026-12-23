'use client'

/** Above the Studio Missions list: how it is drawn, which Missions it holds and the search. */
import { LayoutGrid, LayoutList, Search, Table2 } from 'lucide-react'

export type View = 'grouped' | 'cards' | 'table'
export type ChipKey = 'all' | 'mine' | 'auto' | 'failed'

interface MissionsToolbarProps {
  readonly view: View
  readonly onView: (view: View) => void
  /** The Table view needs a desktop's width. */
  readonly withTable: boolean
  readonly chip: ChipKey
  readonly onChip: (chip: ChipKey) => void
  readonly counts: Readonly<Record<ChipKey, number>>
  readonly search: string
  readonly onSearch: (text: string) => void
}

export function MissionsToolbar({ view, onView, withTable, chip, onChip, counts, search, onSearch }: MissionsToolbarProps) {
  return (
    <div
      style={{
        display: 'flex',
        alignItems: 'center',
        gap: 10,
        flexWrap: 'wrap',
      }}
    >
      <div className="view-toggle" role="group" aria-label="View">
        <button
          type="button"
          className={view === 'grouped' ? 'on' : ''}
          onClick={() => onView('grouped')}
        >
          <LayoutList style={{ width: 11, height: 11 }} />
          Grouped
        </button>
        <button
          type="button"
          className={view === 'cards' ? 'on' : ''}
          onClick={() => onView('cards')}
        >
          <LayoutGrid style={{ width: 11, height: 11 }} />
          Cards
        </button>
        {withTable && (
          <button
            type="button"
            className={view === 'table' ? 'on' : ''}
            onClick={() => onView('table')}
          >
            <Table2 style={{ width: 11, height: 11 }} />
            Table
          </button>
        )}
      </div>

      <div style={{ display: 'inline-flex', gap: 6, flexWrap: 'wrap' }}>
        {(
          [
            { k: 'all', l: 'All', c: counts.all },
            { k: 'mine', l: 'Mine', c: counts.mine },
            { k: 'auto', l: 'Auto-driven', c: counts.auto },
            { k: 'failed', l: 'Failed only', c: counts.failed, tone: 'err' as const },
          ] as { k: ChipKey; l: string; c: number; tone?: 'err' }[]
        ).map((p) => {
          const on = chip === p.k
          return (
            <button
              key={p.k}
              type="button"
              className={`studio-pill ${on ? 'run' : p.tone ?? 'muted'}`}
              onClick={() => onChip(p.k)}
              style={{
                cursor: 'pointer',
                background: on ? 'var(--fg)' : undefined,
                color: on ? 'hsl(var(--background))' : undefined,
                padding: '4px 10px',
                fontSize: 10.5,
              }}
            >
              {p.l}
              <span style={{ opacity: 0.7, fontSize: 10 }}>{p.c}</span>
            </button>
          )
        })}
      </div>

      <div style={{ marginLeft: 'auto', display: 'inline-flex', alignItems: 'center', gap: 8 }}>
        <label
          style={{
            display: 'inline-flex',
            alignItems: 'center',
            gap: 6,
            background: 'var(--paper)',
            border: '1px solid hsl(var(--border))',
            borderRadius: 6,
            padding: '0 10px',
            height: 28,
            minWidth: 220,
          }}
        >
          <Search style={{ width: 12, height: 12, color: 'var(--fg-3)' }} />
          <input
            type="text"
            value={search}
            onChange={(e) => onSearch(e.target.value)}
            placeholder="Find by name, ID, owner…"
            style={{
              border: 0,
              outline: 'none',
              background: 'transparent',
              fontSize: 12,
              color: 'var(--fg)',
              flex: 1,
            }}
          />
        </label>
      </div>
    </div>
  )
}
