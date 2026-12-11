"use client";

/**
 * The key screen's copy button: copies its text, shows a tick for a moment, then the copy icon again. Used for a new
 * key's secret and, for a key with mcp:connect, the lines a client is given (created-key-dialog.tsx). A copy the
 * browser refuses says so: the text stays on the page to select.
 */
import { useState } from "react";
import { Check, Copy } from "lucide-react";
import { toast } from "sonner";

import { Button } from "@/components/ui/button";

/** How long the copy button shows its tick after a copy. */
const COPIED_FEEDBACK_MS = 2000;
/** Said when the browser refuses the copy (a page without clipboard permission). */
export const COPY_REFUSED = "The browser did not allow the copy. Select the text and copy it yourself.";

interface CopyButtonProps {
  /** What is copied. */
  readonly text: string;
  /** The button's accessible name. */
  readonly label: string;
}

// A local install opened over plain http on a LAN has no clipboard: the text stays selectable beside the button.
export function CopyButton({ text, label }: CopyButtonProps) {
  const [copied, setCopied] = useState(false);

  function copy() {
    if (!navigator.clipboard || !text) return;
    navigator.clipboard.writeText(text).then(
      () => {
        setCopied(true);
        setTimeout(() => setCopied(false), COPIED_FEEDBACK_MS);
      },
      () => toast.error(COPY_REFUSED),
    );
  }

  return (
    <Button
      type="button"
      variant="outline"
      size="icon"
      aria-label={label}
      title={label}
      className={`shrink-0 transition-colors ${copied ? "text-success border-green-500" : ""}`}
      onClick={copy}
    >
      {copied ? <Check className="h-4 w-4" /> : <Copy className="h-4 w-4" />}
    </Button>
  );
}
