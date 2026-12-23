"use client";

/**
 * PRD-293 US-409 — the button that copies the workspace's webhook address (the address card, and the new address
 * after Replace). Shows a tick for a moment. A page opened over plain http on a LAN has no clipboard.
 */
import { useEffect, useRef, useState } from "react";
import { Check, Copy } from "lucide-react";

import { OUTLINE_BUTTON } from "@/components/settings/parts/chips";
import { Button } from "@/components/ui/button";
import { cn } from "@/lib/utils";
import { ADDRESS_COPIED, COPIED_SHOWN_MS, COPY_ADDRESS } from "./copy";

export function CopyButton({ text }: { readonly text: string }) {
  const [copied, setCopied] = useState(false);
  const timer = useRef<ReturnType<typeof setTimeout> | null>(null);
  useEffect(() => () => { if (timer.current !== null) clearTimeout(timer.current); }, []);
  const copy = async () => {
    if (!navigator.clipboard) return;
    try {
      await navigator.clipboard.writeText(text);
    } catch (error) {
      console.error("[settings/webhooks] the address was not copied", error);
      return;
    }
    setCopied(true);
    timer.current = setTimeout(() => setCopied(false), COPIED_SHOWN_MS);
  };
  return (
    <Button
      type="button" variant="outline" size="icon" className={cn(OUTLINE_BUTTON, "w-[34px] shrink-0 px-0")}
      aria-label={copied ? ADDRESS_COPIED : COPY_ADDRESS} onClick={() => { void copy(); }}
    >
      {copied ? <Check className="h-4 w-4 text-success" aria-hidden="true" /> : <Copy className="h-4 w-4" aria-hidden="true" />}
    </Button>
  );
}
