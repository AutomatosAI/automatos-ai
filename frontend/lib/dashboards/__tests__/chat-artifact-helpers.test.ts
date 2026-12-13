import { describe, expect, it } from 'vitest'

import {
  buildSpendArtifact,
  buildWeeklyPerformanceArtifact,
  mergeArtifactIntoDashboard,
  switchChartKind,
} from '../chat-artifact-helpers'

describe('chat-artifact-helpers (EXP-022)', () => {
  it('switches every Chart component kind in an A2UI document', () => {
    const spend = buildSpendArtifact('area')
    const pie = switchChartKind(spend.document, 'parts')
    const charts = pie.createSurface.components.filter((c) => c.component === 'Chart')
    expect(charts.length).toBeGreaterThan(0)
    for (const c of charts) expect(c.kind).toBe('parts')
  })

  it('merges a chat artifact into an existing dashboard without ID or feed collisions', () => {
    const existing = buildWeeklyPerformanceArtifact('bar').document
    const duplicate = buildWeeklyPerformanceArtifact('parts').document
    const merged = mergeArtifactIntoDashboard(existing, duplicate, 'c9')

    const ids = merged.createSurface.components.map((c) => c.id)
    expect(new Set(ids).size).toBe(ids.length)
    expect(ids.length).toBe(existing.createSurface.components.length + duplicate.createSurface.components.length - 1)

    const root = merged.createSurface.components.find((c) => c.id === 'root')
    expect(Array.isArray(root?.children) ? root.children.length : 0).toBe(10)

    const feeds = (merged.createSurface.metadata as { extensions: { app_automatos_feeds: Record<string, unknown> } })
      .extensions.app_automatos_feeds
    expect(Object.keys(feeds).some((k) => k.startsWith('c9_'))).toBe(true)
  })
})
