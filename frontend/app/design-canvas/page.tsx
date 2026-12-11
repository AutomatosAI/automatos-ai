'use client'

import { DesignCanvasStudio } from '@/components/design-canvas/design-canvas-studio'
import { MainLayout } from '@/components/layout/main-layout'

/**
 * IDEA-040 / EXP-008 spike route: /design-canvas.
 * Interactive prototype canvas powered by the MIT-extracted @open-codesign/runtime
 * inside a strict sandbox="allow-scripts" iframe, controlled by Auto chat through
 * Automatos's governed LLM plane (/api/design-canvas/chat).
 */
export const dynamic = 'force-dynamic'

export default function DesignCanvasPage() {
  return (
    <MainLayout>
      <DesignCanvasStudio />
    </MainLayout>
  )
}
