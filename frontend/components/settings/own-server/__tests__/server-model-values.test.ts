/**
 * PRD-285 §5.4: the add-model form's values. The size a model reads is required and never
 * guessed; tools are on and images off by default; the most it may write is optional.
 */
import { describe, expect, it } from 'vitest'
import {
  NAME_REQUIRED,
  OUTPUT_INVALID,
  SIZE_REQUIRED,
  changesOf,
  newModelValues,
  readModelValues,
} from '../server-model-values'

describe('newModelValues', () => {
  it('starts with tools on, images off, and the size only when the server reported one', () => {
    expect(newModelValues('gemma-4-26b-it', 32767)).toEqual({
      model_id: 'gemma-4-26b-it',
      context_window: '32767',
      max_output_tokens: '',
      supports_functions: true,
      supports_vision: false,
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

  it('refuses a form with no model name', () => {
    expect(readModelValues({ ...filled, model_id: '  ' })).toEqual({ ok: false, error: NAME_REQUIRED })
  })

  it('refuses a most-it-may-write that is given but not a whole number above 0', () => {
    expect(readModelValues({ ...filled, max_output_tokens: '0' })).toEqual({ ok: false, error: OUTPUT_INVALID })
  })

  it('sends the size as a number and leaves out an empty most-it-may-write', () => {
    expect(readModelValues({ ...filled, model_id: ' gemma-4-26b-it ' })).toEqual({
      ok: true,
      body: { model_id: 'gemma-4-26b-it', context_window: 32767, supports_functions: true, supports_vision: false },
    })
    const withOutput = readModelValues({ ...filled, max_output_tokens: '2048' })
    expect(withOutput.ok && withOutput.body.max_output_tokens).toBe(2048)
  })
})

describe('changesOf', () => {
  it('drops the name, which an added model keeps', () => {
    const changes = changesOf({ model_id: 'llama-local', context_window: 8192, supports_functions: false })
    expect(changes).not.toHaveProperty('model_id')
    expect(changes).toMatchObject({ context_window: 8192, supports_functions: false })
  })
})
