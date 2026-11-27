import { useMemo } from "react";
import { useNavigate } from "react-router-dom";
import { wikiHref, type WikiGraph } from "@/lib/api";

/** Colour by the top abstract class (schema.yaml), so a user, a chat and a file read apart. */
const GROUP_COLOR: Record<string, string> = {
  Actor: "var(--local)",
  Activity: "var(--global)",
  Artifact: "var(--vector)",
  Capability: "var(--good)",
  Concept: "var(--warn)",
};
const color = (group: string) => GROUP_COLOR[group] ?? "var(--muted)";

const W = 760;
const H = 520;

/**
 * A page's one-hop neighbourhood, drawn: the page in the centre, every statement a spoke.
 * Neighbours sit in sectors, one per relation and direction, so "uploaded by" and "attached
 * to" read as groups; the arrow follows the statement (subject -> object). This is the same
 * data as the article and the Data tab, the way the article's links would look on a map.
 */
export default function EgoGraph({ graph }: { graph: WikiGraph }) {
  const navigate = useNavigate();
  const layout = useMemo(() => {
    const groups: { key: string; label: string; inverse: boolean; items: WikiGraph["edges"] }[] = [];
    for (const e of graph.edges) {
      const key = `${e.rel}|${e.inverse}`;
      let g = groups.find((x) => x.key === key);
      if (!g) groups.push((g = { key, label: e.label, inverse: e.inverse, items: [] }));
      g.items.push(e);
    }
    const total = graph.edges.length || 1;
    const gap = groups.length > 1 ? 0.5 : 0;            // slots of empty space between sectors
    const slots = total + gap * groups.length;
    const r = Math.min(W, H) / 2 - 92;
    let slot = gap / 2;
    const nodes: { e: WikiGraph["edges"][number]; x: number; y: number; a: number }[] = [];
    const sectors: { label: string; inverse: boolean; x: number; y: number; a: number }[] = [];
    for (const g of groups) {
      const start = slot;
      for (const e of g.items) {
        const a = ((slot + 0.5) / slots) * Math.PI * 2 - Math.PI / 2;
        nodes.push({ e, a, x: W / 2 + r * Math.cos(a), y: H / 2 + r * Math.sin(a) });
        slot += 1;
      }
      const mid = ((start + slot) / 2 / slots) * Math.PI * 2 - Math.PI / 2;
      sectors.push({ label: g.label, inverse: g.inverse, a: mid, x: W / 2 + (r * 0.52) * Math.cos(mid), y: H / 2 + (r * 0.52) * Math.sin(mid) });
      slot += gap;
    }
    return { nodes, sectors };
  }, [graph]);

  const go = (title: string | null) => title && navigate(wikiHref(title));
  const size = (deg: number) => Math.max(5, Math.min(12, 4 + Math.sqrt(deg) * 1.6));
  const c = graph.center;

  return (
    <div>
      <svg viewBox={`0 0 ${W} ${H}`} className="w-full rounded-card border border-line bg-bg" role="img"
        aria-label={`Graph of ${c.label} and its ${graph.edges.length} neighbours`}>
        <defs>
          <marker id="ego-arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
            <path d="M0,0 L10,5 L0,10 z" fill="var(--muted)" />
          </marker>
        </defs>
        {layout.nodes.map(({ e, x, y }) => {
          // shorten the spoke so the arrow stops at the node's edge
          const dx = x - W / 2, dy = y - H / 2, len = Math.hypot(dx, dy) || 1;
          const pad = size(e.node.degree) + 3, cpad = 18;
          const x1 = W / 2 + (dx / len) * cpad, y1 = H / 2 + (dy / len) * cpad;
          const x2 = x - (dx / len) * pad, y2 = y - (dy / len) * pad;
          return (
            <line key={`l-${e.node.id}-${e.rel}-${e.inverse}`} x1={e.inverse ? x2 : x1} y1={e.inverse ? y2 : y1}
              x2={e.inverse ? x1 : x2} y2={e.inverse ? y1 : y2} stroke="var(--line)" strokeWidth={1.2} markerEnd="url(#ego-arrow)" />
          );
        })}
        {layout.sectors.map((s) => (
          <text key={`s-${s.label}-${s.inverse}`} x={s.x} y={s.y} textAnchor="middle" dominantBaseline="middle"
            className="fill-muted font-mono" fontSize={10.5} style={{ paintOrder: "stroke", stroke: "var(--bg)", strokeWidth: 4 }}>
            {s.label}
          </text>
        ))}
        {layout.nodes.map(({ e, x, y, a }) => {
          const right = Math.cos(a) >= 0;
          const label = e.node.label.length > 26 ? `${e.node.label.slice(0, 25)}…` : e.node.label;
          return (
            <g key={`n-${e.node.id}-${e.rel}-${e.inverse}`} className="cursor-pointer" onClick={() => go(e.node.title)}>
              <title>{`${e.node.title ?? e.node.label} · ${e.node.cls} · ${e.label}`}</title>
              <circle cx={x} cy={y} r={size(e.node.degree)} fill={color(e.node.group)} fillOpacity={0.85}
                stroke="var(--bg)" strokeWidth={1.5} />
              <text x={x + (right ? 1 : -1) * (size(e.node.degree) + 5)} y={y} dominantBaseline="middle"
                textAnchor={right ? "start" : "end"} fontSize={11} className="fill-ink hover:underline"
                style={{ paintOrder: "stroke", stroke: "var(--bg)", strokeWidth: 3 }}>
                {label}
              </text>
            </g>
          );
        })}
        <g>
          <circle cx={W / 2} cy={H / 2} r={15} fill={color(c.group)} stroke="var(--ink)" strokeWidth={2} />
          <text x={W / 2} y={H / 2 + 32} textAnchor="middle" fontSize={13} className="fill-ink font-title font-semibold"
            style={{ paintOrder: "stroke", stroke: "var(--bg)", strokeWidth: 4 }}>
            {c.label.length > 40 ? `${c.label.slice(0, 39)}…` : c.label}
          </text>
        </g>
      </svg>
      <div className="mt-2 flex flex-wrap items-center gap-x-4 gap-y-1 font-mono text-[11px] text-muted">
        {Object.entries(GROUP_COLOR).map(([g, col]) => (
          <span key={g} className="inline-flex items-center gap-1.5">
            <span className="inline-block h-2.5 w-2.5 rounded-full" style={{ background: col }} /> {g}
          </span>
        ))}
        <span>· arrows run subject → object</span>
        {graph.hidden > 0 && <span>· {graph.hidden} more not drawn (see What links here)</span>}
      </div>
    </div>
  );
}
