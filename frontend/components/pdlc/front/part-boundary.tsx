'use client'

import { Component, type ErrorInfo, type ReactNode } from 'react'

import { FRONT_LINK } from './front-styles'

interface PartBoundaryState {
  readonly failed: boolean
}

/** One part of a page that can't be drawn is a line that says so. The rest of the page, and its buttons, stay. */
export class PartBoundary extends Component<{ readonly children: ReactNode }, PartBoundaryState> {
  state: PartBoundaryState = { failed: false }

  static getDerivedStateFromError(): PartBoundaryState {
    return { failed: true }
  }

  componentDidCatch(error: unknown, info: ErrorInfo) {
    console.error('[PDLC] a part of the page could not be drawn:', error, info.componentStack)
  }

  render() {
    if (!this.state.failed) return this.props.children
    return (
      <p role="alert">
        This part could not be shown.{' '}
        <button type="button" className={FRONT_LINK} onClick={() => this.setState({ failed: false })}>Try again</button>
      </p>
    )
  }
}
