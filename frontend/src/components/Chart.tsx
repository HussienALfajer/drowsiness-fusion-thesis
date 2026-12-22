import ReactECharts from "echarts-for-react/lib/core";
import { BarChart, CustomChart, HeatmapChart, LineChart, RadarChart, ScatterChart } from "echarts/charts";
import {
  AxisPointerComponent,
  DataZoomComponent,
  GridComponent,
  LegendComponent,
  MarkAreaComponent,
  MarkLineComponent,
  RadarComponent,
  TitleComponent,
  TooltipComponent,
  VisualMapComponent,
} from "echarts/components";
import * as echarts from "echarts/core";
import { CanvasRenderer, SVGRenderer } from "echarts/renderers";
import { ChartLine, FileImage, FileType, Table2 } from "lucide-react";
import { type ReactNode, useMemo, useState } from "react";
import type { Table } from "../api/client";
import { TOKENS, type Tokens, useTokens } from "../colors";
import { useT } from "../i18n";
import { useUi } from "../store";
import { Card, DataTable } from "./ui";

echarts.use([
  BarChart,
  CustomChart,
  HeatmapChart,
  LineChart,
  RadarChart,
  ScatterChart,
  AxisPointerComponent,
  DataZoomComponent,
  GridComponent,
  LegendComponent,
  MarkAreaComponent,
  MarkLineComponent,
  RadarComponent,
  TitleComponent,
  TooltipComponent,
  VisualMapComponent,
  CanvasRenderer,
  SVGRenderer,
]);

// The options are plain objects; ECharts' own union type rejects many valid
// literals once they are built in pieces.
// eslint-disable-next-line @typescript-eslint/no-explicit-any
export type Option = Record<string, any>;

/** Axis, tooltip and text style shared by all charts. */
export function base(c: Tokens): Option {
  return {
    animation: false,
    textStyle: { fontFamily: "Inter Variable, system-ui, sans-serif", color: c.soft, fontSize: 12 },
    tooltip: {
      backgroundColor: c.raised,
      borderColor: c.line,
      textStyle: { color: c.ink, fontSize: 12 },
      confine: true,
    },
    legend: {
      textStyle: { color: c.ink },
      inactiveColor: c.line,
      top: 0,
      icon: "roundRect",
      itemWidth: 14,
      itemHeight: 4,
    },
  };
}

/** Decimal comma or point as in the rest of the page. */
export const localNumber = (v: number | string): string =>
  typeof v === "number" ? v.toLocaleString(useUi.getState().language, { maximumFractionDigits: 3 }) : v;

export const axis = (c: Tokens, name?: string, more: Option = {}): Option => ({
  name,
  nameLocation: "middle",
  nameGap: 28,
  nameTextStyle: { color: c.soft },
  axisLine: { lineStyle: { color: c.line } },
  axisTick: { show: false },
  axisLabel: { color: c.soft, hideOverlap: true, formatter: localNumber },
  splitLine: { lineStyle: { color: c.line, opacity: 0.6 } },
  ...more,
});

/** Labelled level limits in neutral ink. */
export const limits = (c: Tokens, items: { value: number; label: string }[]): Option => ({
  silent: true,
  symbol: "none",
  lineStyle: { color: c.soft, type: [2, 4], width: 1 },
  label: { color: c.soft, position: "insideStartTop", fontSize: 11, formatter: (p: { name: string }) => p.name },
  data: items.map((i) => ({ yAxis: i.value, name: i.label })),
});

function save(name: string, option: Option, width: number, height: number, type: "png" | "svg") {
  const host = document.createElement("div");
  const chart = echarts.init(host, undefined, {
    renderer: type === "svg" ? "svg" : "canvas",
    width,
    height,
    devicePixelRatio: 3,
  });
  chart.setOption({ ...option, animation: false, dataZoom: undefined });
  const link = document.createElement("a");
  link.href = chart.getDataURL(
    type === "svg" ? { type: "svg" } : { type: "png", pixelRatio: 3, backgroundColor: "#ffffff" },
  );
  link.download = `${name}.${type}`;
  link.click();
  chart.dispose();
}

export interface PlotProps {
  option: (c: Tokens) => Option;
  height: number;
  label: string;
  onEvents?: Record<string, (event: never) => void>;
  onReady?: (chart: echarts.ECharts) => void;
}

/** The bare chart, for places that bring their own frame. */
export function Plot({ option, height, label, onEvents, onReady }: PlotProps) {
  const tokens = useTokens();
  const built = useMemo(() => option(tokens), [option, tokens]);
  return (
    <div role="img" aria-label={label}>
      <ReactECharts
        echarts={echarts}
        option={built}
        notMerge
        lazyUpdate
        style={{ height, width: "100%" }}
        onEvents={onEvents as Record<string, (e: unknown) => void>}
        onChartReady={onReady as (chart: unknown) => void}
      />
    </div>
  );
}

const ICON = "text-soft hover:text-ink hover:bg-raised flex size-8 items-center justify-center rounded-md";

/** A chart in a card, with a table of its data and the export. */
export function ChartCard({
  title,
  hint,
  name,
  table,
  aside,
  className,
  overlay,
  children,
  ...plot
}: Omit<PlotProps, "label"> & {
  title: string;
  hint?: ReactNode;
  /** File name of the export. */
  name: string;
  table: () => Pick<Table, "columns" | "rows">;
  aside?: ReactNode;
  className?: string;
  /** Drawn on top of the chart, for a moving cursor. */
  overlay?: ReactNode;
  children?: ReactNode;
}) {
  const t = useT();
  const [asTable, setAsTable] = useState(false);
  const light = () => plot.option(TOKENS.light);
  return (
    <Card
      title={title}
      hint={hint}
      className={className}
      aside={
        <div className="flex items-center gap-1">
          {aside}
          <button
            type="button"
            className={ICON}
            title={asTable ? t.chart.chart : t.chart.table}
            aria-label={asTable ? t.chart.chart : t.chart.table}
            onClick={() => setAsTable(!asTable)}
          >
            {asTable ? <ChartLine aria-hidden className="size-4" /> : <Table2 aria-hidden className="size-4" />}
          </button>
          <button
            type="button"
            className={ICON}
            title={t.chart.png}
            aria-label={t.chart.png}
            onClick={() => save(name, light(), 900, plot.height, "png")}
          >
            <FileImage aria-hidden className="size-4" />
          </button>
          <button
            type="button"
            className={ICON}
            title={t.chart.svg}
            aria-label={t.chart.svg}
            onClick={() => save(name, light(), 900, plot.height, "svg")}
          >
            <FileType aria-hidden className="size-4" />
          </button>
        </div>
      }
    >
      {asTable ? (
        <DataTable table={table()} limit={300} />
      ) : (
        <div className="relative">
          <Plot {...plot} label={title} />
          {overlay}
        </div>
      )}
      {children}
    </Card>
  );
}
