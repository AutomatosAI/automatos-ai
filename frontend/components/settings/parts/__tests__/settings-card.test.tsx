/**
 * PRD-293 §4.5 — a card that opens and closes: its header is a button with `aria-expanded`; closed, it shows its
 * title, the summary passed in and the "Changed" and "Unsaved" marks, and its rows are hidden but kept; Open all
 * and Close all open and close every card a section lists; a card marked always open has no button. The cards'
 * state starts closed or open, as the section says for all of them or for each (what is kept: ./open-folds.test.tsx).
 */
import { cleanup, fireEvent, render, screen } from '@testing-library/react'
import { afterEach, describe, expect, it } from 'vitest'

import { OpenCloseAll, SettingsCard } from '../settings-card'
import { useCardState, type CardsStart, type CardsStartOf } from '../use-card-state'

const IDS = ['model', 'thinking'] as const

/** The model needs a person: it starts open, the other card closed. */
const modelFirst = (id: string): CardsStart => (id === 'model' ? 'open' : 'closed')

interface SectionProps {
  readonly start: CardsStartOf
  readonly changed?: boolean
  readonly unsaved?: boolean
}

function Section({ start, changed = false, unsaved = false }: SectionProps) {
  const cards = useCardState(IDS, start)
  return (
    <div>
      <OpenCloseAll cards={cards} />
      <SettingsCard title="Model" description="Which model Auto uses." summary="Anthropic · Temperature 0.4"
        changed={changed} unsaved={unsaved} {...cards.bind('model')}>
        <span>Temperature row</span>
      </SettingsCard>
      <SettingsCard title="Thinking" summary="Off" {...cards.bind('thinking')}>
        <span>Effort row</span>
      </SettingsCard>
    </div>
  )
}

function header(title: string) {
  return screen.getByRole('button', { name: new RegExp(`^${title}`) })
}

afterEach(() => {
  cleanup()
})

describe('a card that opens and closes', () => {
  it('starts closed when the section says so: aria-expanded false, the summary shown, the rows hidden', () => {
    render(<Section start="closed" />)
    expect(header('Model')).toHaveAttribute('aria-expanded', 'false')
    expect(screen.getByText('Anthropic · Temperature 0.4')).toBeInTheDocument()
    expect(screen.queryByText('Which model Auto uses.')).toBeNull()
    expect(screen.getByText('Temperature row')).not.toBeVisible()
  })

  it('opens from its header: aria-expanded true, its line in place of the summary, its rows shown', () => {
    render(<Section start="closed" />)
    fireEvent.click(header('Model'))
    expect(header('Model')).toHaveAttribute('aria-expanded', 'true')
    expect(screen.getByText('Which model Auto uses.')).toBeInTheDocument()
    expect(screen.queryByText('Anthropic · Temperature 0.4')).toBeNull()
    expect(screen.getByText('Temperature row')).toBeVisible()
    expect(header('Thinking')).toHaveAttribute('aria-expanded', 'false')
  })

  it('names the rows it opens with aria-controls', () => {
    render(<Section start="closed" />)
    const controls = header('Model').getAttribute('aria-controls')
    expect(controls).toBeTruthy()
    expect(document.getElementById(controls ?? '')).toContainElement(screen.getByText('Temperature row'))
  })

  it('starts open when the section says so', () => {
    render(<Section start="open" />)
    expect(header('Model')).toHaveAttribute('aria-expanded', 'true')
    expect(header('Thinking')).toHaveAttribute('aria-expanded', 'true')
  })

  it('shows "Changed" and "Unsaved" while closed when the section says so', () => {
    render(<Section start="closed" changed unsaved />)
    expect(header('Model')).toHaveAttribute('aria-expanded', 'false')
    expect(screen.getByTestId('card-changed')).toHaveTextContent('Changed')
    expect(screen.getByTestId('unsaved-chip')).toHaveTextContent('Unsaved')
  })

  it('shows neither mark when the section says neither', () => {
    render(<Section start="closed" />)
    expect(screen.queryByText('Changed')).toBeNull()
    expect(screen.queryByText('Unsaved')).toBeNull()
  })

  it('Open all opens every card and Close all closes them', () => {
    render(<Section start="closed" />)
    fireEvent.click(screen.getByRole('button', { name: 'Open all' }))
    expect(header('Model')).toHaveAttribute('aria-expanded', 'true')
    expect(header('Thinking')).toHaveAttribute('aria-expanded', 'true')
    fireEvent.click(screen.getByRole('button', { name: 'Close all' }))
    expect(header('Model')).toHaveAttribute('aria-expanded', 'false')
    expect(header('Thinking')).toHaveAttribute('aria-expanded', 'false')
  })
})

describe('a section that says how each card starts (PRD-315 1.9)', () => {
  it('starts the one that needs a person open, and it can still be closed', () => {
    render(<Section start={modelFirst} />)
    expect(header('Model')).toHaveAttribute('aria-expanded', 'true')
    expect(header('Thinking')).toHaveAttribute('aria-expanded', 'false')
    fireEvent.click(header('Model'))
    expect(header('Model')).toHaveAttribute('aria-expanded', 'false')
  })
})

describe('a card marked always open', () => {
  it('has no button: its title is a heading, its line and rows are shown', () => {
    render(
      <SettingsCard alwaysOpen title="What Auto needs" description="Each item Auto relies on." changed>
        <span>A row</span>
      </SettingsCard>,
    )
    expect(screen.queryByRole('button')).toBeNull()
    expect(screen.getByRole('heading', { name: 'What Auto needs' })).toBeInTheDocument()
    expect(screen.getByText('Each item Auto relies on.')).toBeInTheDocument()
    expect(screen.getByText('A row')).toBeVisible()
    expect(screen.getByTestId('card-changed')).toBeInTheDocument()
  })
})
