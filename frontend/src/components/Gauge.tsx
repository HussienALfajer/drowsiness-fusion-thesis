import type { Level } from "../api/client";
import { useFormat, useT } from "../i18n";
import { LevelChip } from "./ui";

const R = 84;
const point = (value: number, r: number): string => {
  const a = Math.PI * (1 - value / 100);
  return `${(100 + r * Math.cos(a)).toFixed(2)} ${(100 - r * Math.sin(a)).toFixed(2)}`;
};
const arc = (from: number, to: number): string => `M ${point(from, R)} A ${R} ${R} 0 0 1 ${point(to, R)}`;

/** The index on a half circle whose zones are the three levels. */
export function Gauge({
  index,
  level,
  yellowFrom,
  redFrom,
  reason,
}: {
  index: number | null;
  level: Level;
  yellowFrom: number;
  redFrom: number;
  /** Why there is no value; shown instead of the level. */
  reason?: string;
}) {
  const t = useT();
  const f = useFormat();
  const gap = 0.6;
  const zones = [
    { from: 0, to: yellowFrom - gap, name: "green" },
    { from: yellowFrom + gap, to: redFrom - gap, name: "yellow" },
    { from: redFrom + gap, to: 100, name: "red" },
  ] as const;
  const text = index === null ? "–" : f.num(index);
  return (
    <div className="flex flex-col items-center">
      <svg
        viewBox="0 0 200 112"
        className="w-full max-w-72"
        role="img"
        aria-label={`${t.live.mainIndex}: ${text}, ${t.level[level]}`}
      >
        {zones.map((z) => (
          <path
            key={z.name}
            d={arc(z.from, z.to)}
            fill="none"
            strokeWidth={9}
            stroke={`var(--level-${z.name})`}
            opacity={level === z.name ? 1 : 0.28}
          />
        ))}
        {index !== null && (
          <path
            d={`M ${point(index, R - 12)} L ${point(index, R + 9)}`}
            stroke="var(--ink)"
            strokeWidth={3}
            strokeLinecap="round"
          />
        )}
        <text x="100" y="92" textAnchor="middle" fontSize="50" fontWeight="600" fill="var(--ink)">
          {text}
        </text>
        <text x="16" y="111" textAnchor="middle" fontSize="8" fill="var(--soft)">
          0
        </text>
        <text x="184" y="111" textAnchor="middle" fontSize="8" fill="var(--soft)">
          100
        </text>
      </svg>
      <div className="mt-2 flex min-h-12 flex-col items-center gap-1 text-center">
        {index === null && level !== "red" ? (
          <p className="text-soft text-sm">{reason}</p>
        ) : (
          <LevelChip level={level} />
        )}
      </div>
    </div>
  );
}
