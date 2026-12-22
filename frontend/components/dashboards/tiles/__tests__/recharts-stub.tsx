/**
 * PRD-300, more chart kinds — the chart library stood in for in the renderers' tests, as ./colour-each-bar.test.tsx
 * does: each of its parts draws a plain element named by its test id, with the props a test reads as `data-*`
 * attributes, and its children. Nothing is measured and nothing animates. Used as
 * `vi.mock('recharts', async () => (await import('./recharts-stub')).RECHARTS_STUB)`.
 */
import type { ReactNode } from 'react'

/** The props a test reads, written as `data-<name>` (lower case). */
const READ = [
  'dataKey', 'fill', 'stroke', 'stackId', 'layout', 'name', 'innerRadius', 'outerRadius', 'type', 'strokeDasharray',
  'fillOpacity', 'maxBarSize', 'width', 'height', 'x', 'y', 'r',
] as const

type StubProps = Readonly<Record<string, unknown>> & { readonly children?: ReactNode }

function attributesOf(props: StubProps): Record<string, string> {
  const shown = READ.flatMap((key) => {
    const value = props[key]
    if (value === undefined || typeof value === 'function' || typeof value === 'object') return []
    return [[`data-${key.toLowerCase()}`, String(value)] as const]
  })
  const radius = Array.isArray(props.radius) ? [['data-radius', props.radius.join(',')] as const] : []
  const data = Array.isArray(props.data) ? [['data-count', String(props.data.length)] as const] : []
  const margin =
    props.margin !== null && typeof props.margin === 'object' && 'right' in props.margin && typeof props.margin.right === 'number'
      ? [['data-margin-right', String(props.margin.right)] as const]
      : []
  return Object.fromEntries([...shown, ...radius, ...data, ...margin])
}

function part(id: string) {
  return function Part(props: StubProps) {
    return (
      <div data-testid={id} {...attributesOf(props)}>
        {props.children}
      </div>
    )
  }
}

const NAMES = [
  'ComposedChart', 'LineChart', 'PieChart', 'RadarChart', 'ScatterChart', 'Treemap', 'CartesianGrid', 'XAxis', 'YAxis',
  'Tooltip', 'LabelList', 'Line', 'Area', 'Bar', 'Cell', 'Pie', 'Radar', 'PolarGrid', 'PolarAngleAxis', 'Scatter',
  'ReferenceDot', 'ReferenceLine',
] as const

export const RECHARTS_STUB: Readonly<Record<(typeof NAMES)[number], (props: StubProps) => ReactNode>> = Object.fromEntries(
  NAMES.map((name) => [name, part(name)]),
) as Record<(typeof NAMES)[number], (props: StubProps) => ReactNode>
