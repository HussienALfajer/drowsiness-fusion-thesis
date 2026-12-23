import type { Schemas } from "../api/client";
import { useFormat, useT } from "../i18n";

const COUNTS = new Set(["long_closure", "yawn", "head_drop"]);

/** Where each feature lies between its normal and its striking value. */
export function FeatureBars({
  features,
  windows,
  tick,
  waiting = false,
}: {
  features: Schemas["FeatureInfo"][];
  windows: Schemas["WindowInfo"][];
  tick: Schemas["LiveTick"] | null;
  /** Nothing is counted yet, so a zero would be wrong. */
  waiting?: boolean;
}) {
  const t = useT();
  const f = useFormat();
  return (
    <div>
      <ul className="space-y-2.5">
        {features.map((info) => {
          const value = waiting ? null : (tick?.values[info.name] ?? null);
          const coverage = tick?.coverage[info.name] ?? 0;
          const score =
            value === null ? 0 : Math.min(1, Math.max(0, (value - info.normal) / (info.severe - info.normal)));
          // PERCLOS is a share in the data and a percentage for the reader.
          const shown = info.name === "perclos" && value !== null ? 100 * value : value;
          const digits = info.name === "blink_duration" || info.name === "blink_rate" ? 0 : 1;
          // Events are counted within their window, not per minute.
          const counted = COUNTS.has(info.name);
          const seconds = windows.find((w) => w.name === `${info.name}_s`)?.default ?? 60;
          return (
            <li key={info.name} className="text-sm">
              <div className="flex justify-between gap-2">
                <span>{t.features[info.name]}</span>
                <span>
                  {counted && shown !== null ? (
                    t.live.count(f.num(shown), f.num(seconds / 60, seconds % 60 ? 1 : 0))
                  ) : (
                    <>
                      {f.num(shown, digits)} <span className="text-soft">{t.featureUnits[info.name]}</span>
                    </>
                  )}
                </span>
              </div>
              <div className="bg-raised mt-1 h-2 rounded-sm">
                <div className="bg-soft h-2 rounded-sm" style={{ width: `${100 * score}%` }} />
              </div>
              <div
                className="bg-raised mt-0.5 h-0.5"
                role="img"
                aria-label={`${t.live.coverage}: ${f.percent(coverage)}`}
                title={`${t.live.coverage}: ${f.percent(coverage)}`}
              >
                <div className="bg-accent/70 h-0.5" style={{ width: `${100 * coverage}%` }} />
              </div>
            </li>
          );
        })}
      </ul>
      <div className="text-soft mt-2 flex justify-between text-xs">
        <span>{t.live.normal}</span>
        <span className="flex items-center gap-1.5">
          <span className="bg-accent/70 inline-block h-0.5 w-4" /> {t.live.coverage}
        </span>
        <span>{t.live.severe}</span>
      </div>
    </div>
  );
}
