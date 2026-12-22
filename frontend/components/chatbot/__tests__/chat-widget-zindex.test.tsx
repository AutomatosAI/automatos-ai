import { describe, it, expect } from 'vitest'
import { readFileSync } from 'node:fs'
import path from 'node:path'

describe('AutoWidget z-index layering', () => {
  it('uses z-40 so Dialog and Sheet z-50 overlays render above it', () => {
    const widgetSrc = readFileSync(
      path.resolve(__dirname, '../chat-widget.tsx'),
      'utf8',
    )
    const dialogSrc = readFileSync(
      path.resolve(__dirname, '../../ui/dialog.tsx'),
      'utf8',
    )
    const sheetSrc = readFileSync(
      path.resolve(__dirname, '../../ui/sheet.tsx'),
      'utf8',
    )

    expect(widgetSrc).toContain('fixed ${positionClasses[position]} z-40')
    expect(widgetSrc).not.toContain('z-[60]')
    expect(dialogSrc).toContain('z-50')
    expect(sheetSrc).toContain('z-50')
  })
})
