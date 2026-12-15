'use client'

/**
 * PRD-300 §5.14 (US-218, US-233) — "Dashboard components": every component a dashboard may hold (Wave 2b's `List`,
 * `Progress` and `Section` among them), with sample content and the tokens each paints from, then every tile state on
 * a `Stat` and a `Chart`, and on a `List` and a `Progress`. Every chart kind has its sample (./sample-charts.ts), with
 * a pie and a heatmap in states 1 to 6 and the figures a chart cannot draw. Its reader makes themes: styled once
 * through the tokens, every dashboard follows. The page draws fixed sample messages through `DashboardSurface`, with a
 * data model it builds itself: it calls no route. "How this is made" opens from any tile's menu, from the sample.
 */
import { useMemo, useState } from 'react'

import { PageHeader } from '@/components/shared/page-header'
import {
  COMPONENTS_EYEBROW,
  COMPONENTS_FOCUS_NOTE,
  COMPONENTS_LEDE,
  COMPONENTS_STACK_NOTE,
  COMPONENTS_STATES_LEDE,
  COMPONENTS_STATES_TITLE,
  COMPONENTS_TITLE,
  COMPONENTS_TITLE_ACCENT,
  FOR_A_MANAGER,
  FOR_A_MEMBER,
  ON_A_LIST_AND_A_PROGRESS,
  STATE_TITLES,
} from '@/lib/dashboards/labels'
import { CHART_KINDS_CAPTION, CHART_STATES_CAPTION, CHART_UNFIT_CAPTION } from '@/lib/dashboards/labels-charts'

import { DraftingTiles } from '../drafting-tiles'
import { HowMadeSheet } from '../how-made-sheet'
import { INERT_TILE, type TileContextValue } from '../tile-context'
import { Caption, Sample, Section, SectionHead } from './component-sections'
import { chartKindsSample, chartStatesSample, chartUnfitSample } from './sample-charts'
import { chartSample, columnsSample, statSample, tableSample, wordsSample } from './sample-components'
import { groupStatesSample, listSample, progressSample, sectionSample } from './sample-groups'
import { sampleRecord } from './sample-parts'
import { feedStatesSample, pageStateSample, pageStateTiles } from './sample-states'
import { tileFactsOf } from './tile-lookup'

const REFRESHING_STATE = 9
const DRAFTING_STATE = 10
const MARKED_STATE = 11

function samplesOf(now: Date) {
  return {
    stat: statSample(now),
    chart: chartSample(now),
    chartKinds: chartKindsSample(now),
    chartUnfit: chartUnfitSample(now),
    chartStates: chartStatesSample(now, 'sample_chart_states'),
    table: tableSample(now),
    list: listSample(now),
    progress: progressSample(now),
    section: sectionSample(now),
    groups: groupStatesSample(now, 'sample_groups'),
    words: wordsSample(),
    columns: columnsSample(now),
    manager: feedStatesSample(now, 'sample_manager'),
    member: feedStatesSample(now, 'sample_member'),
    refreshing: pageStateSample(now, 'refreshing', STATE_TITLES[REFRESHING_STATE]),
    marked: pageStateSample(now, 'marked', STATE_TITLES[MARKED_STATE]),
  }
}

export function DashboardComponents() {
  const [now] = useState(() => new Date())
  const samples = useMemo(() => samplesOf(now), [now])
  const [asked, setAsked] = useState<string | null>(null)
  const tiles = useMemo(() => {
    const member: TileContextValue = { ...INERT_TILE, onHowMade: setAsked }
    const manager: TileContextValue = { ...member, canManage: true }
    const marked = pageStateTiles('marked')
    return {
      member,
      manager,
      refreshing: { ...manager, refreshing: true },
      marked: { ...manager, changedIds: new Set([marked.stat]), selectedId: marked.chart },
    }
  }, [])
  const facts = asked === null ? null : tileFactsOf(Object.values(samples), asked)

  return (
    <div className="mx-auto flex w-full max-w-[1240px] flex-col gap-8 px-7 pb-10 pt-6">
      <PageHeader eyebrow={COMPONENTS_EYEBROW} title={COMPONENTS_TITLE} titleAccent={COMPONENTS_TITLE_ACCENT} lede={COMPONENTS_LEDE} />
      <Section>
        <SectionHead name="Stat" />
        <Sample message={samples.stat} tile={tiles.manager} />
      </Section>
      <Section>
        <SectionHead name="Chart" />
        <Sample message={samples.chart} tile={tiles.manager} />
        <Caption>{CHART_KINDS_CAPTION}</Caption>
        <Sample message={samples.chartKinds} tile={tiles.manager} />
        <Caption>{CHART_UNFIT_CAPTION}</Caption>
        <Sample message={samples.chartUnfit} tile={tiles.manager} />
      </Section>
      <Section>
        <SectionHead name="Table" />
        <Sample message={samples.table} tile={tiles.manager} />
      </Section>
      <Section>
        <SectionHead name="List" />
        <Sample message={samples.list} tile={tiles.manager} />
      </Section>
      <Section>
        <SectionHead name="Progress" />
        <Sample message={samples.progress} tile={tiles.manager} />
      </Section>
      <Section>
        <SectionHead name="Heading" />
        <SectionHead name="Text" />
        <Sample message={samples.words} tile={tiles.manager} />
      </Section>
      <Section>
        <SectionHead name="Section" />
        <Sample message={samples.section} tile={tiles.manager} />
      </Section>
      <Section>
        <SectionHead name="Columns" />
        <Sample message={samples.columns} tile={tiles.manager} />
      </Section>
      <Section>
        <SectionHead name="Stack" />
        <p className="font-mono text-[10.5px] text-muted-foreground">{COMPONENTS_STACK_NOTE}</p>
      </Section>
      <Section>
        <h2 className="font-serif text-[20px] font-medium">{COMPONENTS_STATES_TITLE}</h2>
        <p className="text-[13.5px] text-muted-foreground">{COMPONENTS_STATES_LEDE}</p>
        <Caption>{FOR_A_MANAGER}</Caption>
        <Sample message={samples.manager} tile={tiles.manager} />
        <Caption>{FOR_A_MEMBER}</Caption>
        <Sample message={samples.member} tile={tiles.member} />
        <Caption>{ON_A_LIST_AND_A_PROGRESS}</Caption>
        <Sample message={samples.groups} tile={tiles.manager} />
        <Caption>{CHART_STATES_CAPTION}</Caption>
        <Sample message={samples.chartStates} tile={tiles.manager} />
        <Sample message={samples.refreshing} tile={tiles.refreshing} />
        <h3 className="pt-1.5 font-serif text-[20px] font-medium">{STATE_TITLES[DRAFTING_STATE]}</h3>
        <DraftingTiles />
        <Sample message={samples.marked} tile={tiles.marked} />
        <p className="font-mono text-[10.5px] text-muted-foreground">{COMPONENTS_FOCUS_NOTE}</p>
      </Section>
      {facts && (
        <HowMadeSheet
          open
          onOpenChange={(open) => {
            if (!open) setAsked(null)
          }}
          label={facts.label}
          kind={facts.kind}
          feed={facts.feed}
          tones={facts.tones}
          dashboard={sampleRecord(now)}
        />
      )}
    </div>
  )
}
