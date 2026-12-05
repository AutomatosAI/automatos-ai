"use client";

/**
 * PRD-293 US-409 (D22) — Replace address: what it would change (the preview, read each time the confirm opens and
 * again on Retry), the replace itself through `useStepUp` (a hosted person confirms it's them; the local edition
 * sends it as it is), and its answer, held in this component's state only until the person closes it.
 *
 * The workspace is read again (the section's own address read) once the answer is closed, or when the control
 * goes away with it open. Not before: that read marks the workspace as loading, and the Settings page then draws
 * its loading shape in place of every section, which would take the new address and each channel's outcome off
 * the screen before the person has read them.
 */
import { useCallback, useEffect, useRef, useState } from "react";

import {
  previewWebhookAddressReplace, replaceWebhookAddress,
  type WebhookAddressChannelOutcome, type WebhookAddressPreview, type WebhookAddressReplaced,
} from "@/lib/settings/webhook-address";
import { useStepUp } from "@/lib/theme-host/api";
import { previewFailure, replaceRefusal } from "./replace-errors";

type PreviewState =
  | { readonly phase: "idle" }
  | { readonly phase: "loading" }
  | { readonly phase: "failed"; readonly message: string }
  | { readonly phase: "ready"; readonly preview: WebhookAddressPreview };

/** A replace's answer as this screen keeps it: the new address (never the bare key) and each channel's outcome. */
export interface ReplaceResult {
  readonly address: string | null;
  readonly channels: readonly WebhookAddressChannelOutcome[];
}

export interface ReplaceAddressOptions {
  /** Hands the section the new address, for its address card. */
  readonly onReplaced: (address: string | null) => void;
  /** Reads the section's address again (the workspace read). */
  readonly refresh: () => Promise<void>;
}

const IDLE: PreviewState = { phase: "idle" };
const LOADING: PreviewState = { phase: "loading" };
/** The ticket of a section that has gone: no read answers into it. */
const GONE = -1;

/** The preview, read on demand (the confirm opening, Retry); only the latest read's answer is kept. */
function usePreview() {
  const [state, setState] = useState<PreviewState>(IDLE);
  const latest = useRef(0);
  useEffect(() => () => { latest.current = GONE; }, []);
  const read = useCallback(() => {
    const ticket = latest.current + 1;
    latest.current = ticket;
    setState(LOADING);
    previewWebhookAddressReplace().then(
      (preview) => { if (latest.current === ticket) setState({ phase: "ready", preview }); },
      (error: unknown) => { if (latest.current === ticket) setState({ phase: "failed", message: previewFailure(error) }); },
    );
  }, []);
  const forget = useCallback(() => {
    latest.current += 1;
    setState(IDLE);
  }, []);
  return { state, read, forget };
}

/** Reads the workspace again when an open answer is closed or goes away; never while it is on the screen. */
function useRefreshAfter(result: ReplaceResult | null, refresh: () => Promise<void>) {
  const latest = useRef(refresh);
  useEffect(() => { latest.current = refresh; }, [refresh]);
  useEffect(() => {
    if (result === null) return undefined;
    return () => { void latest.current(); };
  }, [result]);
}

export function useReplaceAddress({ onReplaced, refresh }: ReplaceAddressOptions) {
  const preview = usePreview();
  const replace = useStepUp(replaceWebhookAddress);
  const [result, setResult] = useState<ReplaceResult | null>(null);
  useRefreshAfter(result, refresh);

  /** For the confirm box: a refusal is thrown as the sentence it shows, and nothing is replaced. */
  const run = useCallback(async () => {
    let answer: WebhookAddressReplaced;
    try {
      answer = await replace();
    } catch (error) {
      throw replaceRefusal(error);
    }
    setResult({ address: answer.webhook_url, channels: answer.channels });
    onReplaced(answer.webhook_url);
  }, [replace, onReplaced]);

  const { read, forget } = preview;
  const done = useCallback(() => {
    setResult(null);
    forget();
  }, [forget]);

  return { preview: preview.state, readPreview: read, result, run, done };
}
