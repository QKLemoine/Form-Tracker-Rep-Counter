// Drawing for the Plan panel: the two-week forecast and the fatigue-limit trade-off curve, as
// inline SVG. Everything drawn here is numbers and fixed labels, never text the user typed.

import type { FrontierPoint, Plan, Prescription } from "./model/planner";

const W = 320;
const PAD = { left: 30, right: 8, top: 8, bottom: 22 };

const scaleX = (value: number, min: number, max: number) => PAD.left + ((value - min) / (max - min || 1)) * (W - PAD.left - PAD.right);
const scaleY = (value: number, max: number, height: number) => height - PAD.bottom - (value / (max || 1)) * (height - PAD.top - PAD.bottom);
const path = (points: [number, number][]) => points.map(([x, y], i) => `${i ? "L" : "M"}${x.toFixed(1)},${y.toFixed(1)}`).join("");
/** A closed band between an upper and a lower line. */
const band = (upper: [number, number][], lower: [number, number][]) => `${path(upper)}${path([...lower].reverse()).replace("M", "L")}Z`;

/** Faint guides at the axis top and half way. */
const grid = (max: number, height: number) =>
  [max, max / 2].map((v) => `<line x1="${PAD.left}" x2="${W - PAD.right}" y1="${scaleY(v, max, height).toFixed(1)}" y2="${scaleY(v, max, height).toFixed(1)}" class="grid" />`).join("");

/** A round axis top a little above `value`. */
function niceMax(value: number): number {
  const step = 10 ** Math.floor(Math.log10(Math.max(value, 1)));
  return Math.ceil((value * 1.1) / step) * step;
}

/**
 * Forecast for the chosen plan: fatigue effect with its 95% band against the limit, adaptation
 * effect with its band, and a tick on each planned training day. Values are in deg/s of speed.
 */
export function forecastChart(plan: Plan): string {
  const H = 150;
  const f = plan.best.forecast;
  const days = f.length;
  const max = niceMax(Math.max(plan.fatigueLimit * 1.15, ...f.map((d) => d.fatigue.upper), ...f.map((d) => d.adaptation.upper)));
  const x = (day: number) => scaleX(day, 0, days);
  const y = (v: number) => scaleY(Math.max(0, v), max, H);
  const line = (pick: (d: (typeof f)[number]) => number) => f.map((d): [number, number] => [x(d.day), y(pick(d))]);
  const sessions = plan.best.candidate.days
    .map((p, i) => (p ? `<circle cx="${x(i + 0.5).toFixed(1)}" cy="${H - PAD.bottom}" r="2.5" class="tick" />` : ""))
    .join("");
  const limitY = y(plan.fatigueLimit).toFixed(1);
  return `<svg viewBox="0 0 ${W} ${H}" class="chart" role="img" aria-label="Two-week forecast of fatigue and adaptation">
    <line x1="${PAD.left}" x2="${W - PAD.right}" y1="${H - PAD.bottom}" y2="${H - PAD.bottom}" class="axis" />
    ${grid(max, H)}
    <text x="${PAD.left - 4}" y="${PAD.top + 4}" class="label end">${max}</text>
    <text x="${PAD.left - 4}" y="${H - PAD.bottom}" class="label end">0</text>
    <path d="${band(line((d) => d.adaptation.upper), line((d) => d.adaptation.lower))}" class="band adaptation" />
    <path d="${band(line((d) => d.fatigue.upper), line((d) => d.fatigue.lower))}" class="band fatigue" />
    <line x1="${PAD.left}" x2="${W - PAD.right}" y1="${limitY}" y2="${limitY}" class="limit" />
    <rect x="${W - PAD.right - 62}" y="${Number(limitY) - 18}" width="62" height="15" rx="4" class="flag" />
    <text x="${W - PAD.right - 31}" y="${Number(limitY) - 7}" class="label limit-label">your limit</text>
    <path d="${path(line((d) => d.adaptation.mean))}" class="line adaptation" />
    <path d="${path(line((d) => d.fatigue.mean))}" class="line fatigue" />
    ${sessions}
    <text x="${PAD.left}" y="${H - 4}" class="label">today</text>
    <text x="${W - PAD.right}" y="${H - 4}" class="label end">+${days} days</text>
  </svg>`;
}

/** Training stimulus the best safe plan builds up (its objective) at each fatigue limit, with the chosen limit marked. */
export function frontierChart(points: readonly FrontierPoint[], threshold: number): string {
  const H = 110;
  const usable = points.filter((p): p is FrontierPoint & { objective: number } => p.objective !== null);
  if (usable.length === 0) return "";
  const min = points[0].threshold;
  const maxT = points.at(-1)!.threshold;
  const max = niceMax(Math.max(...usable.map((p) => p.objective)));
  const x = (t: number) => scaleX(t, min, maxT);
  const y = (v: number) => scaleY(Math.max(0, v), max, H);
  const nearest = usable.reduce((best, p) => (Math.abs(p.threshold - threshold) < Math.abs(best.threshold - threshold) ? p : best));
  return `<svg viewBox="0 0 ${W} ${H}" class="chart" role="img" aria-label="Training stimulus the best plan builds up at each fatigue limit">
    <line x1="${PAD.left}" x2="${W - PAD.right}" y1="${H - PAD.bottom}" y2="${H - PAD.bottom}" class="axis" />
    ${grid(max, H)}
    <text x="${PAD.left - 4}" y="${PAD.top + 4}" class="label end">${max}</text>
    <path d="${path(usable.map((p) => [x(p.threshold), y(p.objective)]))}" class="line adaptation" />
    <circle cx="${x(nearest.threshold).toFixed(1)}" cy="${y(nearest.objective).toFixed(1)}" r="4" class="dot" />
    <text x="${PAD.left}" y="${H - 4}" class="label">${Math.round(min * 100)}% limit</text>
    <text x="${W - PAD.right}" y="${H - 4}" class="label end">${Math.round(maxT * 100)}%</text>
  </svg>`;
}

export const describePrescription = (p: Prescription) => `${p.sets} sets, ending each at ${Math.round(p.cutoff * 100)}% velocity loss`;
