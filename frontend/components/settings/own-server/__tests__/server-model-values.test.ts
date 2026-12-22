/**
 * PRD-285 §5.4: the add-model form's values. The size a model reads is required and never
 * guessed; tools are on and images off by default; the most it may write is optional.
 */
import { describe, expect, it } from 'vitest'
import {
  MAX_TOKEN_COUNT,
  NAME_REQUIRED,
  OUTPUT_INVALID,
  SIZE_REQUIRED,
  addedModelValues,
  changesOf,
  newModelValues,
  readModelValues,
} from '../server-model-values'
import type { CatalogModel } from '@/components/models/model-types'

describe('newModelValues', () => {
  it('starts with tools on, images and thinking off, and the size only when the server reported one', () => {
    expect(newModelValues('gemma-4-26b-it', 32767)).toEqual({
      model_id: 'gemma-4-26b-it',
      context_window: '32767',
      max_output_tokens: '',
      supports_functions: true,
      supports_vision: false,
      supports_reasoning: false,
    })
    expect(newModelValues('qwen-small', null).context_window).toBe('')
    expect(newModelValues().model_id).toBe('')
  })
})

describe('readModelValues', () => {
  const filled = { ...newModelValues('gemma-4-26b-it', 32767) }

  it('refuses a form with no size, a zero size, or a size that is not a whole number', () => {
    for (const size of ['', '   ', '0', '12.5', 'lots']) {
      expect(readModelValues({ ...filled, context_window: size })).toEqual({ ok: false, error: SIZE_REQUIRED })
    }
  })

  it('refuses a size or a most-it-may-write above 10,000,000 and accepts 10,000,000', () => {
    expect(MAX_TOKEN_COUNT).toBe(10_000_000)
    expect(readModelValues({ ...filled, context_window: '10000001' })).toEqual({ ok: false, error: SIZE_REQUIRED })
    expect(readModelValues({ ...filled, max_output_tokens: '10000001' })).toEqual({ ok: false, error: OUTPUT_INVALID })
    const atBound = readModelValues({ ...filled, context_window: '10000000', max_output_tokens: '10000000' })
    expect(atBound.ok && atBound.body).toMatchObject({ context_window: 10_000_000, max_output_tokens: 10_000_000 })
  })

  it('refuses a form with no model name', () => {
    expect(readModelValues({ ...filled, model_id: '  ' })).toEqual({ ok: false, error: NAME_REQUIRED })
  })

  it('refuses a most-it-may-write that is given but not a whole number above 0', () => {
    expect(readModelValues({ ...filled, max_output_tokens: '0' })).toEqual({ ok: false, error: OUTPUT_INVALID })
  })

  it('sends the size as a number and leaves out an empty most-it-may-write', () => {
    expect(readModelValues({ ...filled, model_id: ' gemma-4-26b-it ' })).toEqual({
      ok: true,
      body: { model_id: 'gemma-4-26b-it', context_window: 32767, supports_functions: true, supports_vision: false, supports_reasoning: false },
    })
    const withOutput = readModelValues({ ...filled, max_output_tokens: '2048' })
    expect(withOutput.ok && withOutput.body.max_output_tokens).toBe(2048)
  })
})

describe('changesOf', () => {
  /** An added model that has its own "most it may write". */
  const withOutput = { ...newModelValues('llama-local', 8192), max_output_tokens: '2048' }
  /** An added model on the default (the backend reports no number of its own). */
  const onDefault = newModelValues('llama-local', 8192)
  const body = { model_id: 'llama-local', context_window: 8192, supports_functions: false, supports_vision: false, supports_reasoning: false }

  it('drops the name, which an added model keeps', () => {
    const changes = changesOf(body, onDefault)
    expect(changes).not.toHaveProperty('model_id')
    expect(changes).toMatchObject({ context_window: 8192, supports_functions: false })
  })

  it('sends max_output_tokens: null when the field is cleared, to reset it to the default', () => {
    expect(changesOf(body, withOutput)).toHaveProperty('max_output_tokens', null)
  })

  it('leaves max_output_tokens out when it is left as it was', () => {
    expect(changesOf({ ...body, max_output_tokens: 2048 }, withOutput)).not.toHaveProperty('max_output_tokens')
    expect(changesOf(body, onDefault)).not.toHaveProperty('max_output_tokens')
  })

  it('sends a new number when it changed', () => {
    expect(changesOf({ ...body, max_output_tokens: 1024 }, withOutput)).toHaveProperty('max_output_tokens', 1024)
    expect(changesOf({ ...body, max_output_tokens: 1024 }, onDefault)).toHaveProperty('max_output_tokens', 1024)
  })
})

describe('the thinking mark', () => {
  it('reads an added model\'s mark, an unset mark as off, and sends it on add and change', () => {
    const row = { model_id: 'qwen-thinking', context_window: 65536, max_output_tokens: 0, supports_functions: true, supports_vision: false }
    expect(addedModelValues({ ...row, supports_reasoning: true } as CatalogModel).supports_reasoning).toBe(true)
    expect(addedModelValues({ ...row, supports_reasoning: null } as CatalogModel).supports_reasoning).toBe(false)
    const read = readModelValues({ ...newModelValues('qwen-thinking', 65536), supports_reasoning: true })
    expect(read.ok && read.body.supports_reasoning).toBe(true)
    const body = { model_id: 'qwen-thinking', context_window: 65536, supports_functions: true, supports_vision: false, supports_reasoning: true }
    expect(changesOf(body, newModelValues('qwen-thinking', 65536))).toHaveProperty('supports_reasoning', true)
  })
})

describe('readModelValues for POST', () => {
  it('never sends null: an empty most-it-may-write is left out', () => {
    const read = readModelValues(newModelValues('gemma-4-26b-it', 32767))
    expect(read.ok && read.body).not.toHaveProperty('max_output_tokens')
  })
})
