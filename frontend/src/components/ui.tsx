import { AlertTriangle, CircleCheck, CircleHelp, Eye, OctagonAlert } from "lucide-react";
import { type ButtonHTMLAttributes, type ReactNode, useEffect, useId, useRef } from "react";
import { ApiError, type Level, type Table } from "../api/client";
import { useFormat, useLocal, useT } from "../i18n";

export function PageTitle({ children, aside }: { children: ReactNode; aside?: ReactNode }) {
  return (
    <div className="mb-4 flex min-h-9 flex-wrap items-center justify-between gap-3">
      <h1 className="text-xl font-semibold tracking-tight">{children}</h1>
      {aside}
    </div>
  );
}

export function Card({
  title,
  hint,
  aside,
  className = "",
  children,
}: {
  title?: ReactNode;
  hint?: ReactNode;
  aside?: ReactNode;
  className?: string;
  children: ReactNode;
}) {
  return (
    <section className={`border-line bg-panel min-w-0 rounded-lg border p-4 ${className}`}>
      {(title || aside) && (
        <div className="mb-3 flex items-start justify-between gap-x-4">
          <div className="min-w-0">
            <h2 className="font-medium">{title}</h2>
            {hint && <p className="text-soft text-sm">{hint}</p>}
          </div>
          {aside}
        </div>
      )}
      {children}
    </section>
  );
}

const LOOKS = {
  primary: "bg-accent text-on-accent hover:opacity-90 font-medium",
  plain: "bg-raised text-ink hover:bg-line",
  danger: "border border-danger text-danger hover:bg-danger/10",
};

export function Button({
  look = "plain",
  className = "",
  ...rest
}: ButtonHTMLAttributes<HTMLButtonElement> & { look?: keyof typeof LOOKS }) {
  return (
    <button
      type="button"
      {...rest}
      className={`inline-flex min-h-9 items-center justify-center gap-2 rounded-md px-3 text-sm transition-colors duration-150 disabled:cursor-not-allowed disabled:opacity-50 ${LOOKS[look]} ${className}`}
    />
  );
}

export interface Option<T extends string> {
  value: T;
  label: string;
}

export function Select<T extends string>({
  label,
  value,
  options,
  onChange,
  disabled,
  className = "",
}: {
  label: string;
  value: T;
  options: Option<T>[];
  onChange: (value: T) => void;
  disabled?: boolean;
  className?: string;
}) {
  return (
    <label className={`flex min-w-0 flex-col gap-1 text-sm ${className}`}>
      <span className="text-soft">{label}</span>
      <select
        value={value}
        disabled={disabled}
        onChange={(e) => onChange(e.target.value as T)}
        className="border-line bg-raised text-ink min-h-9 w-full rounded-md border px-2 disabled:opacity-50"
      >
        {options.map((o) => (
          <option key={o.value} value={o.value}>
            {o.label}
          </option>
        ))}
      </select>
    </label>
  );
}

export function Segmented<T extends string>({
  label,
  value,
  options,
  onChange,
}: {
  label: string;
  value: T;
  options: Option<T>[];
  onChange: (value: T) => void;
}) {
  const name = useId();
  return (
    <fieldset className="min-w-0">
      <legend className="sr-only">{label}</legend>
      <div className="border-line bg-raised inline-flex flex-wrap rounded-md border p-0.5">
        {options.map((o) => (
          <label
            key={o.value}
            className={`has-focus-visible:outline-accent rounded px-2.5 py-1 text-sm has-focus-visible:outline-2 ${
              o.value === value ? "bg-panel text-ink font-medium" : "text-soft hover:text-ink"
            }`}
          >
            <input
              type="radio"
              name={name}
              className="sr-only"
              checked={o.value === value}
              onChange={() => onChange(o.value)}
            />
            {o.label}
          </label>
        ))}
      </div>
    </fieldset>
  );
}

export function Slider({
  label,
  value,
  min,
  max,
  step,
  digits = 0,
  onChange,
}: {
  label: string;
  value: number;
  min: number;
  max: number;
  step: number;
  digits?: number;
  onChange: (value: number) => void;
}) {
  const f = useFormat();
  const id = useId();
  return (
    <div className="grid grid-cols-[minmax(0,1fr)_auto] items-center gap-x-3 text-sm">
      <label htmlFor={id} className="text-soft truncate">
        {label}
      </label>
      <output htmlFor={id}>{f.num(value, digits)}</output>
      <input
        id={id}
        type="range"
        className="col-span-2 h-6 w-full"
        min={min}
        max={max}
        step={step}
        value={value}
        onChange={(e) => onChange(Number(e.target.value))}
      />
    </div>
  );
}

const LEVEL_LOOK = {
  green: { icon: CircleCheck, className: "text-level-green border-level-green/50" },
  yellow: { icon: AlertTriangle, className: "text-level-yellow border-level-yellow/50" },
  red: { icon: OctagonAlert, className: "text-level-red border-level-red/60" },
  unknown: { icon: CircleHelp, className: "text-soft border-line" },
};

export function LevelChip({ level }: { level: Level }) {
  const t = useT();
  const { icon: Icon, className } = LEVEL_LOOK[level];
  return (
    <span
      className={`inline-flex items-center gap-1.5 rounded-full border px-2.5 py-0.5 text-sm whitespace-nowrap ${className}`}
    >
      <Icon aria-hidden className="size-3.5" />
      {t.level[level]}
    </span>
  );
}

export function Loading() {
  const t = useT();
  return (
    <p role="status" className="text-soft flex items-center gap-2 p-6 text-sm">
      <Eye aria-hidden className="size-4 animate-pulse" />
      {t.common.loading}
    </p>
  );
}

export function Notice({ children, tone = "info" }: { children: ReactNode; tone?: "info" | "warn" }) {
  const Icon = tone === "warn" ? AlertTriangle : CircleHelp;
  return (
    <div className="border-line bg-raised/50 flex gap-3 rounded-md border px-3 py-2 text-sm">
      <Icon aria-hidden className="text-soft mt-0.5 size-4 shrink-0" />
      <div className="min-w-0">{children}</div>
    </div>
  );
}

export function useErrorText() {
  const t = useT();
  const local = useLocal();
  return (error: unknown): string => {
    if (error instanceof ApiError) {
      if (error.status === 0) return t.common.serverDown;
      if (error.detail) return local(error.detail, "message");
    }
    return t.common.unexpected;
  };
}

export function Failure({ error, onRetry }: { error: unknown; onRetry?: () => void }) {
  const t = useT();
  const text = useErrorText();
  return (
    <div role="alert" className="border-danger/50 text-danger rounded-md border px-3 py-2 text-sm">
      <p>{text(error)}</p>
      {onRetry && (
        <Button className="mt-2" onClick={onRetry}>
          {t.common.retry}
        </Button>
      )}
    </div>
  );
}

export function Stat({
  label,
  value,
  hint,
  second,
}: {
  label: string;
  value: ReactNode;
  hint?: string;
  second?: ReactNode;
}) {
  return (
    <div className="min-w-0">
      <div className="text-soft text-sm">{label}</div>
      <div className="text-xl font-medium">{value}</div>
      {second && <div className="text-soft text-sm">{second}</div>}
      {hint && <div className="text-soft text-xs">{hint}</div>}
    </div>
  );
}

export function DataTable({ table, limit = 100 }: { table: Pick<Table, "columns" | "rows">; limit?: number }) {
  const f = useFormat();
  const t = useT();
  const rows = table.rows.slice(0, limit);
  // One number of digits per column, so that values can be compared.
  const digits = table.columns.map((_, i) => {
    const numbers = table.rows.map((r) => r[i]).filter((v): v is number => typeof v === "number");
    if (numbers.every(Number.isInteger)) return 0;
    return Math.max(...numbers.map(Math.abs)) < 10 ? 3 : 1;
  });
  const show = (v: number | string | boolean | null, i: number): string =>
    typeof v === "number"
      ? f.num(v, digits[i])
      : typeof v === "boolean"
        ? v
          ? t.common.yes
          : t.common.no
        : (v ?? "–");
  return (
    <div>
      <div className="max-h-96 overflow-auto" tabIndex={0} role="region" aria-label={t.chart.table}>
        <table className="w-full border-collapse text-sm">
          <thead className="bg-panel sticky top-0 z-10">
            <tr>
              {table.columns.map((c, i) => (
                <th
                  key={`${c}-${i}`}
                  scope="col"
                  className={`border-line text-soft border-b px-2 py-1.5 align-bottom font-medium ${i === 0 ? "bg-panel sticky left-0 whitespace-nowrap" : ""} ${rows.some((r) => typeof r[i] === "number") ? "text-right" : "text-left"}`}
                >
                  {c}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {rows.map((row, k) => (
              <tr key={k} className="border-line/60 border-b last:border-0">
                {row.map((v, i) => (
                  <td
                    key={i}
                    className={`px-2 py-1 whitespace-nowrap ${i === 0 ? "bg-panel sticky left-0" : ""} ${typeof v === "number" ? "text-right" : ""}`}
                  >
                    {show(v, i)}
                  </td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      {table.rows.length > limit && (
        <p className="text-soft mt-2 text-xs">{t.chart.rowsShown(limit, table.rows.length)}</p>
      )}
    </div>
  );
}

/** Modal on the native element: focus trap, Escape and backdrop included. */
export function Dialog({
  open,
  title,
  onClose,
  children,
}: {
  open: boolean;
  title: string;
  onClose: () => void;
  children: ReactNode;
}) {
  const ref = useRef<HTMLDialogElement>(null);
  const id = useId();
  useEffect(() => {
    const dialog = ref.current;
    if (!dialog) return;
    if (open && !dialog.open) dialog.showModal();
    if (!open && dialog.open) dialog.close();
  }, [open]);
  return (
    <dialog
      ref={ref}
      aria-labelledby={id}
      onCancel={(e) => {
        e.preventDefault();
        onClose();
      }}
      className="border-line bg-panel text-ink m-auto w-[min(34rem,calc(100vw-2rem))] rounded-lg border p-5 backdrop:bg-black/60"
    >
      <h2 id={id} className="mb-3 text-lg font-semibold">
        {title}
      </h2>
      {open && children}
    </dialog>
  );
}
