/**
 * PRD-287 — "In use" compares providers by their canonical names, as the keys tab does: a route stored
 * under a legacy alias still names the catalogue row.
 */
import { describe, expect, it } from 'vitest'

import { isSameRoute } from '../model-types'
import { model } from './model-fixtures'

describe('isSameRoute', () => {
  const bedrock = model({ model_id: 'claude-x', serving_provider: 'bedrock' })

  it('matches a route stored under an alias of the serving provider', () => {
    expect(isSameRoute({ model_id: 'claude-x', provider: 'aws_bedrock' }, bedrock)).toBe(true)
    expect(isSameRoute({ model_id: 'claude-x', provider: ' Bedrock ' }, bedrock)).toBe(true)
  })

  it('matches when the row is served under the alias', () => {
    const azure = model({ model_id: 'gpt-x', serving_provider: 'azure_openai' })
    expect(isSameRoute({ model_id: 'gpt-x', provider: 'azure' }, azure)).toBe(true)
  })

  it('does not match another provider or another model', () => {
    expect(isSameRoute({ model_id: 'claude-x', provider: 'anthropic' }, bedrock)).toBe(false)
    expect(isSameRoute({ model_id: 'claude-y', provider: 'bedrock' }, bedrock)).toBe(false)
  })

  it('a route that names no provider matches on the model id alone', () => {
    expect(isSameRoute({ model_id: 'claude-x' }, bedrock)).toBe(true)
  })
})
