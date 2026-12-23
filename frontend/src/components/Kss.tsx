import { useMutation } from "@tanstack/react-query";
import { useEffect, useState } from "react";
import { post, type Schemas } from "../api/client";
import { useT } from "../i18n";
import { Button, Dialog, Failure } from "./ui";

/** The question of the study mode. The measurement goes on behind it. */
export function KssDialog({ open, onDone, onLater }: { open: boolean; onDone: () => void; onLater: () => void }) {
  const t = useT();
  const [value, setValue] = useState<number | null>(null);
  const { mutate, error, isPending, reset } = useMutation({
    mutationFn: (answer: number) => post<Schemas["KssResponse"]>("/api/live/kss", { value: answer }),
    onSuccess: onDone,
  });
  useEffect(() => {
    if (!open) return;
    reset();
    setValue(null);
    const pick = (e: KeyboardEvent) => {
      if (/^[1-9]$/.test(e.key) && !e.repeat) setValue(Number(e.key));
    };
    window.addEventListener("keydown", pick);
    return () => window.removeEventListener("keydown", pick);
  }, [open, reset]);
  return (
    <Dialog open={open} title={t.live.kssTitle} onClose={onLater}>
      <p className="text-soft mb-3 text-sm">{t.live.kssHint}</p>
      <ol className="space-y-1">
        {t.live.kss.map((text, i) => (
          <li key={i}>
            <button
              type="button"
              disabled={isPending}
              aria-pressed={value === i + 1}
              onClick={() => setValue(i + 1)}
              className={`flex min-h-10 w-full items-center gap-3 rounded-md px-3 text-left ${value === i + 1 ? "bg-accent text-on-accent" : "bg-raised hover:bg-line"}`}
            >
              <span className="w-4 font-semibold">{i + 1}</span>
              {text}
            </button>
          </li>
        ))}
      </ol>
      {error && (
        <div className="mt-3">
          <Failure error={error} />
        </div>
      )}
      <div className="mt-4 flex justify-end gap-2">
        <Button onClick={onLater}>{t.live.kssLater}</Button>
        <Button look="primary" disabled={value === null || isPending} onClick={() => value !== null && mutate(value)}>
          {t.live.kssConfirm}
        </Button>
      </div>
    </Dialog>
  );
}
