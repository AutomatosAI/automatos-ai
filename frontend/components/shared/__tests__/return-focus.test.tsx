/** PRD-315 8.5: closing the shared question leaves the keyboard where it was, not at the top of the page. */
import { useState } from 'react'
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { afterEach, describe, expect, it } from 'vitest'

import { DropdownMenu, DropdownMenuContent, DropdownMenuItem, DropdownMenuTrigger } from '@/components/ui/dropdown-menu'
import { DeleteConfirmation } from '../delete-confirmation'

function Row({ onConfirm = () => undefined }: { onConfirm?: () => void }) {
  const [asking, setAsking] = useState(false)
  return (
    <>
      <button type="button" onClick={() => setAsking(true)}>Delete the row</button>
      <DropdownMenu>
        <DropdownMenuTrigger>Row menu</DropdownMenuTrigger>
        <DropdownMenuContent>
          <DropdownMenuItem onSelect={() => setAsking(true)}>Delete</DropdownMenuItem>
        </DropdownMenuContent>
      </DropdownMenu>
      <DeleteConfirmation open={asking} onOpenChange={setAsking} onConfirm={onConfirm} />
    </>
  )
}

afterEach(cleanup)

describe('the focus after the question closes', () => {
  it('goes back to the button that asked', async () => {
    render(<Row />)
    await userEvent.click(screen.getByRole('button', { name: 'Delete the row' }))
    await userEvent.click(await screen.findByRole('button', { name: 'Cancel' }))
    await waitFor(() => expect(screen.getByRole('button', { name: 'Delete the row' })).toHaveFocus())
  })

  it('goes back to the menu’s button when a menu item asked', async () => {
    render(<Row />)
    fireEvent.keyDown(screen.getByRole('button', { name: 'Row menu' }), { key: 'Enter' })
    fireEvent.click(await screen.findByRole('menuitem', { name: 'Delete' }))
    await userEvent.click(await screen.findByRole('button', { name: 'Cancel' }))
    await waitFor(() => expect(screen.getByRole('button', { name: 'Row menu' })).toHaveFocus())
  })
})
