/**
 * Backend API Keys Settings Tab Component
 * =======================================
 *
 * Shows the install's provider keys. The tab has no system-setting fields of its own.
 */

import React from 'react'
import { PlatformApiKeysCard } from './PlatformApiKeysCard'

export default function BackendAPIKeysSettingsTab() {
  return (
    <div className="space-y-6">
      {/* Platform LLM Provider Keys (moved from Settings > API Keys) */}
      <PlatformApiKeysCard />
    </div>
  )
}
