import { useQuery } from "@tanstack/react-query";
import { useState } from "react";
import { api, asNumber, records, type Schemas, type Table } from "../api/client";
import { FUSERS, splitSystem, type Tokens } from "../colors";
import { axis, base, ChartCard, type Option, Plot } from "../components/Chart";
import { Card, DataTable, Failure, Loading, Notice, PageTitle, Segmented, Select } from "../components/ui";
import { useFormat, useT } from "../i18n";

type Row = Record<string, number | string | boolean | null>;
const CRITERIA = ["separation", "ordering", "quiet", "stability", "response", "robustness"] as const;
const pick = (rows: Row[], columns: string[]): Pick<Table, "columns" | "rows"> => ({
  columns,
  rows: rows.map((r) => columns.map((c) => r[c] ?? null)),
});

function useName() {
  const t = useT();
  return (system: string) => {
    const [type, tuned] = splitSystem(system);
    if (system === "linear") return `${t.fusers["linear"]} (${t.evaluation.system})`;
    return `${t.fusers[type] ?? type}${tuned ? `, ${t.tuned}` : ""}`;
  };
}

/** Filled for selected parameters, hollow for defaults. */
const dot = (c: Tokens, system: string, size = 11): Option => {
  const [type, tuned] = splitSystem(system);
  const color = c.fusers[type] ?? c.ink;
  return {
    symbolSize: size,
    itemStyle: { color: tuned ? color : c.panel, borderColor: color, borderWidth: 2, opacity: 1 },
  };
};

/** A horizontal line through every row: interval or critical distance. */
const span = (color: string, width: number): Option => ({
  type: "custom",
  silent: true,
  encode: { x: [1, 2], y: 0 },
  renderItem: (_: unknown, a: { value: (i: number) => number; coord: (p: number[]) => number[] }) => {
    const [x1, y] = a.coord([a.value(1), a.value(0)]);
    const [x2] = a.coord([a.value(2), a.value(0)]);
    return { type: "line", shape: { x1, x2, y1: y, y2: y }, style: { stroke: color, lineWidth: width } };
  },
});

function Forest({ systems }: { systems: Row[] }) {
  const t = useT();
  const f = useFormat();
  const name = useName();
  const rows = [...systems].sort((a, b) => asNumber(b["separation_auc"]) - asNumber(a["separation_auc"]));
  const option = (c: Tokens): Option => ({
    ...base(c),
    grid: { left: 190, right: 48, top: 8, bottom: 44 },
    tooltip: {
      ...base(c).tooltip,
      formatter: (p: { dataIndex: number }) => {
        const r = rows[p.dataIndex] ?? {};
        return `${name(String(r["system"]))}<br/>AUC ${f.num(asNumber(r["separation_auc"]), 2)} [${f.num(asNumber(r["separation_auc_lo"]), 2)}; ${f.num(asNumber(r["separation_auc_hi"]), 2)}]`;
      },
    },
    xAxis: axis(c, t.evaluation.aucAxis, {
      type: "value",
      min: 0.4,
      max: 1,
      axisLabel: { color: c.soft, formatter: (v: number) => f.num(v, 1) },
    }),
    yAxis: axis(c, undefined, {
      type: "category",
      inverse: true,
      data: rows.map((r) => name(String(r["system"]))),
      splitLine: { show: false },
      axisLabel: { color: c.ink },
    }),
    series: [
      {
        ...span(c.soft, 1.5),
        data: rows.map((r, i) => [i, asNumber(r["separation_auc_lo"]), asNumber(r["separation_auc_hi"])]),
      },
      {
        type: "scatter",
        z: 3,
        label: {
          show: true,
          position: "top",
          distance: 3,
          color: c.ink,
          backgroundColor: c.panel,
          formatter: (p: { value: number[] }) => f.num(p.value[0], 2),
        },
        data: rows.map((r, i) => ({ value: [asNumber(r["separation_auc"]), i], ...dot(c, String(r["system"])) })),
        markLine: {
          silent: true,
          symbol: "none",
          label: { show: false },
          lineStyle: { color: c.soft, type: "dashed", width: 1 },
          data: [{ xAxis: asNumber(rows.find((r) => r["system"] === "linear")?.["separation_auc"]) }],
        },
      },
    ],
  });
  return (
    <ChartCard
      title={t.evaluation.auc}
      hint={t.evaluation.filled}
      name="auc-comparison"
      option={option}
      height={430}
      table={() =>
        pick(rows, [
          "system",
          "separation_auc",
          "separation_auc_lo",
          "separation_auc_hi",
          "auc_minus_baseline",
          "auc_minus_baseline_lo",
          "auc_minus_baseline_hi",
        ])
      }
    />
  );
}

function Ranks({ friedman }: { friedman: Row[] }) {
  const t = useT();
  const f = useFormat();
  const name = useName();
  const [family, setFamily] = useState("tuned");
  const [measure, setMeasure] = useState("placement");
  const row = friedman.find((r) => r["family"] === family && (r["measure"] ?? "robustness") === measure);
  const p = asNumber(row?.["p"]);
  const cd = asNumber(row?.["critical_difference"]);
  const ranks = Object.entries(row ?? {})
    .filter(([k, v]) => k.startsWith("rank_") && typeof v === "number")
    .map(([k, v]) => ({ system: k.slice(5), rank: asNumber(v) }))
    .sort((a, b) => a.rank - b.rank);
  const pairs = ranks.flatMap((a, i) =>
    ranks.slice(i + 1).flatMap((b) => (b.rank - a.rank > cd ? [`${name(a.system)} – ${name(b.system)}`] : [])),
  );
  const option = (c: Tokens): Option => ({
    ...base(c),
    grid: { left: 190, right: 48, top: 8, bottom: 44 },
    tooltip: {
      ...base(c).tooltip,
      formatter: (x: { dataIndex: number }) => {
        const r = ranks[x.dataIndex];
        return r ? `${name(r.system)}: ${f.num(r.rank, 2)}` : "";
      },
    },
    xAxis: axis(c, t.evaluation.ranksAxis, {
      type: "value",
      min: 1,
      max: Math.ceil(Math.max(ranks.length, ...ranks.map((r) => r.rank + cd / 2))),
    }),
    yAxis: axis(c, undefined, {
      type: "category",
      inverse: true,
      data: ranks.map((r) => name(r.system)),
      splitLine: { show: false },
      axisLabel: { color: c.ink },
    }),
    series: [
      { ...span(c.line, 9), data: ranks.map((r, i) => [i, r.rank - cd / 2, r.rank + cd / 2]) },
      {
        type: "scatter",
        z: 3,
        label: {
          show: true,
          position: "top",
          distance: 3,
          color: c.ink,
          formatter: (x: { value: number[] }) => f.num(x.value[0], 2),
        },
        data: ranks.map((r, i) => ({ value: [r.rank, i], ...dot(c, r.system) })),
      },
    ],
  });
  return (
    <ChartCard
      title={t.evaluation.ranks}
      hint={`${t.evaluation.ranksHint} ${t.evaluation.filledShort}`}
      name={`ranks-${family}-${measure}`}
      option={option}
      height={330}
      table={() => ({
        columns: [t.lab.method, t.evaluation.ranksAxis],
        rows: ranks.map((r) => [name(r.system), r.rank]),
      })}
    >
      <div className="mt-2 flex flex-wrap items-end justify-between gap-3">
        <p className="text-sm">
          {t.evaluation.friedman(f.p(p))}. {p < 0.05 ? t.evaluation.significant : t.evaluation.notSignificant}{" "}
          {pairs.length ? t.evaluation.pairs(pairs.join("; ")) : t.evaluation.noPair}
        </p>
        <div className="flex flex-wrap items-end gap-3">
          <Segmented
            label={t.evaluation.family}
            value={family}
            onChange={setFamily}
            options={["default", "tuned"].map((v) => ({ value: v, label: t.evaluation.families[v] ?? v }))}
          />
          <Select
            label={t.evaluation.measure}
            value={measure}
            onChange={setMeasure}
            options={["placement", "level_accuracy", "stability", "robustness"].map((v) => ({
              value: v,
              label: t.evaluation.measures[v] ?? v,
            }))}
          />
        </div>
      </div>
    </ChartCard>
  );
}

/** 0 = worst, 1 = best of all systems, per criterion. */
export function scale(criteria: Row[], key: string): (value: number) => number {
  const values = criteria.map((r) => asNumber(r[key]));
  const lo = Math.min(...values);
  const hi = Math.max(...values);
  return (v) => (hi > lo ? (v - lo) / (hi - lo) : 0.5);
}

function Radars({ criteria }: { criteria: Row[] }) {
  const t = useT();
  const scales = Object.fromEntries(CRITERIA.map((k) => [k, scale(criteria, k)]));
  const values = (system: string) => {
    const r = criteria.find((x) => x["system"] === system);
    return CRITERIA.map((k) => Math.round(1000 * (scales[k]?.(asNumber(r?.[k])) ?? 0)) / 1000);
  };
  const one =
    (type: string) =>
    (c: Tokens): Option => ({
      ...base(c),
      tooltip: { show: false },
      radar: {
        indicator: CRITERIA.map((k) => ({ name: t.evaluation.criteria[k], max: 1 })),
        radius: "62%",
        axisName: { color: c.soft, fontSize: 11 },
        splitNumber: 2,
        splitArea: { show: false },
        splitLine: { lineStyle: { color: c.line } },
        axisLine: { lineStyle: { color: c.line } },
      },
      series: [
        {
          type: "radar",
          symbolSize: 5,
          data: [
            {
              value: values(type),
              lineStyle: { color: c.fusers[type], type: "dashed", width: 1.4 },
              itemStyle: { color: c.fusers[type] },
              symbol: "none",
            },
            {
              value: values(`${type}_tuned`),
              lineStyle: { color: c.fusers[type], width: 2 },
              itemStyle: { color: c.fusers[type] },
              areaStyle: { color: c.fusers[type], opacity: 0.18 },
            },
          ],
        },
      ],
    });
  return (
    <div className="grid gap-x-4 gap-y-2 sm:grid-cols-2 xl:grid-cols-3">
      {FUSERS.map((type) => (
        <figure key={type} className="min-w-0">
          <figcaption className="text-center text-sm font-medium">{t.fusers[type]}</figcaption>
          <Plot option={one(type)} height={230} label={`${t.evaluation.radar}: ${t.fusers[type]}`} />
        </figure>
      ))}
    </div>
  );
}

function RobustnessCurves({ rows }: { rows: Row[] }) {
  const t = useT();
  const f = useFormat();
  const [kind, setKind] = useState("false_closure");
  const [family, setFamily] = useState("default");
  const tuned = family === "tuned";
  const amounts = [...new Set(rows.filter((r) => r["kind"] === kind).map((r) => asNumber(r["amount"])))].sort((a, b) =>
    kind === "fps" ? b - a : a - b,
  );
  const value = (system: string, amount: number) =>
    asNumber(
      rows.find((r) => r["kind"] === kind && r["system"] === system && asNumber(r["amount"]) === amount)?.["mae"],
    );
  const digits = kind === "drop" || kind === "noise" ? 2 : 0;
  const option = (c: Tokens): Option => ({
    ...base(c),
    grid: { left: 52, right: 16, top: 52, bottom: 44 },
    tooltip: { ...base(c).tooltip, trigger: "axis", valueFormatter: (v: number) => f.num(v, 1) },
    xAxis: axis(c, t.evaluation.disturbanceAxis[kind], {
      type: "category",
      data: amounts.map((a) => f.num(a, digits)),
    }),
    yAxis: axis(c, t.evaluation.mae, { type: "value", min: 0, nameGap: 32 }),
    series: FUSERS.map((type) => ({
      type: "line",
      name: t.fusers[type],
      symbol: "circle",
      symbolSize: 7,
      lineStyle: { width: 2, color: c.fusers[type] },
      itemStyle: { color: tuned ? c.fusers[type] : c.panel, borderColor: c.fusers[type], borderWidth: 2 },
      data: amounts.map((a) => value(tuned ? `${type}_tuned` : type, a)),
    })),
  });
  return (
    <ChartCard
      title={t.evaluation.robustness}
      hint={t.evaluation.filledShort}
      name={`robustness-${kind}-${family}`}
      option={option}
      height={330}
      aside={
        <Select
          label={t.evaluation.disturbance}
          value={kind}
          onChange={setKind}
          options={Object.entries(t.evaluation.disturbances).map(([v, label]) => ({ value: v, label }))}
        />
      }
      table={() =>
        pick(
          rows.filter((r) => r["kind"] === kind),
          ["system", "amount", "mae", "kappa", "auc"],
        )
      }
    >
      <div className="mt-2">
        <Segmented
          label={t.evaluation.family}
          value={family}
          onChange={setFamily}
          options={["default", "tuned"].map((v) => ({ value: v, label: t.evaluation.families[v] ?? v }))}
        />
      </div>
    </ChartCard>
  );
}

function Pareto({ criteria }: { criteria: Row[] }) {
  const t = useT();
  const f = useFormat();
  const name = useName();
  const option = (c: Tokens): Option => ({
    ...base(c),
    grid: { left: 60, right: 24, top: 16, bottom: 44 },
    tooltip: {
      ...base(c).tooltip,
      formatter: (p: { dataIndex: number; value: number[] }) =>
        `${name(String(criteria[p.dataIndex]?.["system"]))}<br/>AUC ${f.num(p.value[0], 2)} · ${f.num(p.value[1], 2)}`,
    },
    xAxis: axis(c, t.evaluation.paretoX, {
      type: "value",
      min: 0.65,
      max: 0.95,
      axisLabel: { color: c.soft, formatter: (v: number) => f.num(v, 2) },
    }),
    yAxis: axis(c, t.evaluation.paretoY, {
      type: "value",
      min: 0,
      max: 1,
      nameGap: 38,
      inverse: true,
      axisLabel: { color: c.soft, formatter: (v: number) => f.num(v, 1) },
    }),
    series: [
      {
        type: "scatter",
        labelLayout: { moveOverlap: "shiftY" },
        data: criteria.map((r) => {
          const system = String(r["system"]);
          const [type, tuned] = splitSystem(system);
          const front = r["pareto"] === true;
          const look = dot(c, system, front ? 15 : 10);
          return {
            value: [asNumber(r["separation"]), -asNumber(r["stability"])],
            ...look,
            itemStyle: front
              ? {
                  color: tuned ? c.fusers[type] : c.panel,
                  opacity: 1,
                  borderColor: tuned ? c.ink : c.fusers[type],
                  borderWidth: tuned ? 2 : 4,
                }
              : look["itemStyle"],
            label: {
              show: front,
              position: "right",
              color: c.ink,
              fontSize: 11,
              formatter: tuned ? t.fusers[type] : `${t.fusers[type]} (${t.evaluation.families["default"]})`,
            },
          };
        }),
      },
    ],
  });
  return (
    <ChartCard
      title={t.evaluation.pareto}
      hint={`${t.evaluation.paretoHint} ${t.evaluation.filledShort}`}
      name="pareto"
      option={option}
      height={330}
      table={() => pick(criteria, ["system", ...CRITERIA, "pareto"])}
    />
  );
}

const COLUMNS = [
  "separation_auc",
  "ordering_tau",
  "alert_index",
  "staged_index",
  "alert_yellow_share",
  "alert_red_share",
  "variation_per_min",
  "flips_per_min",
  "response_share",
  "latency_median_s",
  "violation_share",
];

export default function Evaluation() {
  const t = useT();
  const name = useName();
  const f = useFormat();
  const data = useQuery({
    queryKey: ["evaluation"],
    queryFn: () => api<Schemas["EvaluationSummary"]>("/api/evaluation/summary"),
  });
  if (data.error) return <Failure error={data.error} onRetry={() => void data.refetch()} />;
  if (!data.data) return <Loading />;
  const e = data.data;
  const systems = records(e.systems);
  const criteria = records(e.criteria);
  const robustness = records(e.robustness);
  // The headline is read from the table, so it cannot outlive a new result.
  const better = systems.some(
    (r) =>
      r["system"] !== "linear" &&
      (asNumber(r["auc_minus_baseline_lo"]) > 0 || asNumber(r["auc_minus_baseline_hi"]) < 0),
  );
  return (
    <>
      <PageTitle>{t.evaluation.title}</PageTitle>
      {!e.available || !systems.length ? (
        <Notice tone="warn">{t.evaluation.missing}</Notice>
      ) : (
        <div className="space-y-4">
          <Card>
            <p className="text-lg font-medium">{better ? t.evaluation.headlineOther : t.evaluation.headline}</p>
            <p className="text-soft mt-1 text-sm">
              {better ? t.evaluation.headlineOtherText : t.evaluation.headlineText} {t.evaluation.caveat}
            </p>
          </Card>
          <div className="grid items-start gap-4 xl:grid-cols-2">
            <Forest systems={systems} />
            <Ranks friedman={[...records(e.friedman), ...records(e.robustness_friedman)]} />
            {criteria.length > 0 && <Pareto criteria={criteria} />}
            {robustness.length > 0 && <RobustnessCurves rows={robustness} />}
          </div>
          {criteria.length > 0 && (
            <Card title={t.evaluation.radar} hint={`${t.evaluation.radarHint} ${t.evaluation.radarLines}`}>
              <Radars criteria={criteria} />
            </Card>
          )}
          <Card title={t.evaluation.table}>
            <DataTable
              table={{
                columns: [
                  t.lab.method,
                  t.evaluation.columns["difference"] ?? "",
                  ...COLUMNS.map((k) => t.evaluation.columns[k] ?? k),
                ],
                rows: systems.map((r) => [
                  name(String(r["system"])),
                  r["system"] === "linear"
                    ? null
                    : `${f.num(asNumber(r["auc_minus_baseline"]), 2)} [${f.num(asNumber(r["auc_minus_baseline_lo"]), 2)}; ${f.num(asNumber(r["auc_minus_baseline_hi"]), 2)}]`,
                  ...COLUMNS.map((k) =>
                    typeof r[k] === "number" && k.endsWith("_share") ? 100 * r[k] : (r[k] ?? null),
                  ),
                ]),
              }}
            />
          </Card>
        </div>
      )}
    </>
  );
}
