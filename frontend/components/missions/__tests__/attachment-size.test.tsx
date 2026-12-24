/** A file attached to a new Mission says its size as the rest of the app does. */
import { render, screen } from '@testing-library/react'
import { expect, it } from 'vitest'

import { AttachmentsField } from '../create-mission-attachments'
import type { MissionAttachments } from '../use-mission-attachments'

it('writes the size of an attached file in the shared form', () => {
  const file = new File(['x'.repeat(12 * 1024)], 'brief.pdf', { type: 'application/pdf' })
  const uploads = {
    dropzone: { getRootProps: () => ({}), getInputProps: () => ({}), isDragActive: false },
    files: [{ file, status: 'done' }],
    removeFile: () => undefined,
  } as unknown as MissionAttachments
  render(<AttachmentsField uploads={uploads} />)
  expect(screen.getByText('12.0 KB')).toBeInTheDocument()
})
