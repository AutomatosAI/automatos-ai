/**
 * PRD-300, more chart kinds — a made-up dashboard for the edits of a chart's kind, a target's ring and a figure's
 * trend: a chart of each data family (points from one or two series feeds, pairs, a grid), a literal chart of each,
 * a figure whose feed has a trend and one whose feed has none, a figure with no `feed` whose value is bound to the
 * trend feed, a figure written as a number, and a figure against its target.
 */
import type { PageComponent, PageMessage } from '../types'
import { CATALOG_ID, SURFACE_ID } from './fixtures'

const at = (key: string, field = 'points') => ({ '@path': `/feeds/${key}/data/${field}` })
const SOURCE = { kind: 'automatos', read: 'board.stats', params: {} }

export const CHART_FEEDS = {
  orders: { source: SOURCE, shape: { kind: 'series', rows: '/rows', x: { field: '/day', bucket: 'day' }, y: { agg: 'count' } } },
  last_week: { source: SOURCE, shape: { kind: 'series', rows: '/rows', x: { field: '/day', bucket: 'day' }, y: { agg: 'count' } } },
  spend: { source: SOURCE, shape: { kind: 'pairs', rows: '/rows', x: { field: '/visits' }, y: { field: '/spend' }, label: '/name' } },
  tickets: {
    source: SOURCE,
    shape: { kind: 'grid', rows: '/rows', x: { field: '/opened', bucket: 'day' }, group: { field: '/status' }, y: { agg: 'count' } },
  },
  signups: { source: SOURCE, shape: { kind: 'count', rows: '/rows', trend: { field: '/joined', bucket: 'week' } } },
  plain: { source: SOURCE, shape: { kind: 'count', rows: '/rows' } },
}

export const CHART_PARTS: readonly PageComponent[] = [
  {
    id: 'root',
    component: 'Stack',
    children: [
      'one',
      'two',
      'pairs',
      'grid',
      'literal',
      'literal_grid',
      'literal_scatter',
      'joined',
      'flat',
      'bound_only',
      'written',
      'goal',
      'note',
    ],
  },
  { id: 'one', component: 'Chart', label: 'Orders', kind: 'bar', series: [{ label: 'Orders', points: at('orders') }], feed: 'orders' },
  {
    id: 'two',
    component: 'Chart',
    label: 'Orders and last week',
    kind: 'bar',
    series: [{ label: 'Orders', points: at('orders') }, { label: 'Last week', points: at('last_week') }],
    feed: 'orders',
  },
  { id: 'pairs', component: 'Chart', label: 'Visits and spend', kind: 'scatter', series: [{ label: 'Shoppers', points: at('spend') }], feed: 'spend' },
  { id: 'grid', component: 'Chart', label: 'Tickets', kind: 'heatmap', series: [{ label: 'Tickets', points: at('tickets') }], feed: 'tickets' },
  { id: 'literal', component: 'Chart', label: 'Plan', kind: 'line', series: [{ label: 'Plan', points: [{ x: 'Mon', y: 2 }] }] },
  {
    id: 'literal_grid',
    component: 'Chart',
    label: 'Rota',
    kind: 'bar-stacked',
    series: [{ label: 'Rota', points: [{ x: 'Mon', y: 2, group: 'Early' }] }],
  },
  { id: 'literal_scatter', component: 'Chart', label: 'Sizes', kind: 'scatter', series: [{ label: 'Sizes', points: [{ x: 1, y: 2 }] }] },
  { id: 'joined', component: 'Stat', label: 'Sign-ups', value: at('signups', 'value'), feed: 'signups' },
  { id: 'flat', component: 'Stat', label: 'Plain', value: at('plain', 'value'), feed: 'plain' },
  { id: 'bound_only', component: 'Stat', label: 'New sign-ups', value: at('signups', 'value') },
  { id: 'written', component: 'Stat', label: 'Seats', value: 42 },
  { id: 'goal', component: 'Progress', label: 'Sign-ups goal', value: at('signups', 'value'), of: 500, feed: 'signups' },
  { id: 'note', component: 'Text', text: 'Made-up figures.' },
]

export const CHART_DOCUMENT: PageMessage = {
  version: '1.0',
  createSurface: {
    surfaceId: SURFACE_ID,
    catalogId: CATALOG_ID,
    components: CHART_PARTS,
    metadata: { extensions: { app_automatos_feeds: CHART_FEEDS } },
  },
}
