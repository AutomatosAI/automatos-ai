/**
 * PRD-291 §4.10 — drives a rail's small menu of sub-entries (rail-sub-menu.tsx, the app's Radix
 * dropdown) in jsdom the way the app's other dropdown tests do (theme-choice-menus.test.tsx):
 * ResizeObserver is stubbed, since jsdom has no layout and Radix's popper may observe the menu.
 */
import { act, createEvent, fireEvent } from '@testing-library/react'
import { vi } from 'vitest'

const PRIMARY_BUTTON = 0

/** jsdom has no layout: Radix's popper may observe the menu's size. */
export function stubLayoutObserver(): void {
  vi.stubGlobal('ResizeObserver', class {
    observe() {}
    unobserve() {}
    disconnect() {}
  })
}

/**
 * A press with the primary button, as Radix's trigger reads it. jsdom has no PointerEvent, so the
 * button and ctrlKey are set on the event as a browser would.
 */
export function pressWithPointer(element: HTMLElement): void {
  const press = createEvent.pointerDown(element)
  Object.defineProperty(press, 'button', { value: PRIMARY_BUTTON })
  Object.defineProperty(press, 'ctrlKey', { value: false })
  fireEvent(element, press)
}

/** Lets effects, and Radix's focus moves (a tick after the key), finish. */
export async function settle(): Promise<void> {
  await act(async () => {
    await new Promise((resolve) => setTimeout(resolve, 0))
  })
}
