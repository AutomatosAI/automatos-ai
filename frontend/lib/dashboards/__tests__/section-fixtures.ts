/**
 * PRD-300 US-230 to US-232 — a dashboard with two sections, for the edits' and the editor's tests: "Orders" holds a
 * row (a figure and a figure against a target bound to its own source) and a list; a paragraph sits between it and
 * "This week", which holds one chart. Neutral sample values.
 */
import type { PageComponent, PageMessage } from '../types'
import { CATALOG_ID, SURFACE_ID, WORKED_FEEDS } from './fixtures'

export const GROUPED_COMPONENTS: readonly PageComponent[] = [
  { id: 'root', component: 'Stack', children: ['title', 'orders', 'note', 'week'] },
  { id: 'title', component: 'Heading', text: 'Orders and tasks' },
  { id: 'orders', component: 'Section', title: 'Orders', children: ['figures', 'latest_list'] },
  { id: 'figures', component: 'Columns', children: ['orders_count', 'month'] },
  { id: 'orders_count', component: 'Stat', label: 'Orders since Monday', value: { '@path': '/feeds/orders/data/total' }, feed: 'orders' },
  {
    id: 'month',
    component: 'Progress',
    label: 'Orders this month',
    value: { '@path': '/feeds/orders/data/total' },
    of: { '@path': '/feeds/goal/data/value' },
    feed: 'orders',
  },
  { id: 'latest_list', component: 'List', label: 'Latest orders', items: { '@path': '/feeds/orders/data/rows' }, limit: 5, feed: 'orders' },
  { id: 'note', component: 'Text', text: 'Read every morning.' },
  { id: 'week', component: 'Section', title: 'This week', children: ['tasks_chart'] },
  {
    id: 'tasks_chart',
    component: 'Chart',
    label: 'Tasks by status',
    kind: 'bar',
    series: [{ label: 'Tasks', points: { '@path': '/feeds/tasks/data/points' } }],
    feed: 'tasks',
  },
]

const GOAL_FEED = { source: { kind: 'automatos', read: 'board.stats', params: { period: '30d' } }, shape: { kind: 'value' } }

export const GROUPED_DOCUMENT: PageMessage = {
  version: '1.0',
  createSurface: {
    surfaceId: SURFACE_ID,
    catalogId: CATALOG_ID,
    components: GROUPED_COMPONENTS,
    metadata: { extensions: { app_automatos_feeds: { ...WORKED_FEEDS, goal: GOAL_FEED } } },
  },
}

/** The grouped dashboard with its components changed. */
export function groupedWith(components: readonly PageComponent[]): PageMessage {
  return { ...GROUPED_DOCUMENT, createSurface: { ...GROUPED_DOCUMENT.createSurface, components } }
}
