/**
 * PRD-300 US-208: small implementations of the seven dashboard components, for the tests of this folder only.
 * They draw plain text, so a test can read a figure; the real ones, with the app's look, are the Tiles builder's.
 * A `Button` (US-221) raises its action when pressed, so a test can see what the surface hands its host.
 */
import { Fragment, type ReactNode } from 'react'
import { createComponentImplementation } from '@a2ui/react'

import { ButtonApi, ChartApi, ColumnsApi, HeadingApi, StackApi, StatApi, TableApi, TextApi } from '@/lib/a2ui/apis'

function Children({ ids, buildChild }: { ids: readonly string[]; buildChild: (id: string) => ReactNode }) {
  return (
    <div>
      {ids.map((id) => (
        <Fragment key={id}>{buildChild(id)}</Fragment>
      ))}
    </div>
  )
}

const TestStack = createComponentImplementation(StackApi, ({ props, buildChild }) => (
  <Children ids={props.children} buildChild={buildChild} />
))

const TestColumns = createComponentImplementation(ColumnsApi, ({ props, buildChild }) => (
  <Children ids={props.children} buildChild={buildChild} />
))

const TestHeading = createComponentImplementation(HeadingApi, ({ props }) => <h2>{props.text}</h2>)

const TestText = createComponentImplementation(TextApi, ({ props }) => <p>{props.text}</p>)

const TestStat = createComponentImplementation(StatApi, ({ props }) => <p>{`${props.label}: ${String(props.value)}`}</p>)

const TestChart = createComponentImplementation(ChartApi, ({ props }) => (
  <p>{`${props.label}: ${props.series.map((series) => series.label).join(', ')}`}</p>
))

const TestTable = createComponentImplementation(TableApi, ({ props }) => (
  <p>{`${props.label}: ${Array.isArray(props.rows) ? props.rows.length : 0} rows`}</p>
))

const TestButton = createComponentImplementation(ButtonApi, ({ props }) => (
  <button type="button" onClick={() => void props.action()}>
    {props.label}
  </button>
))

export const TEST_IMPLEMENTATIONS = [TestStack, TestColumns, TestHeading, TestText, TestStat, TestChart, TestTable, TestButton]
