import { useEffect, useMemo, useRef, useState, type ReactNode } from "react";
import { Link, useLocation, useNavigate, useParams, useSearchParams } from "react-router-dom";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import clsx from "clsx";
import { BookOpen, ClipboardCheck, Dices, ExternalLink, FileText, Link2, Network, Search, Shuffle } from "lucide-react";
import { getWikiPage, searchWiki, wikiHref, type WikiHit, type WikiPage } from "@/lib/api";
import { useExplorer } from "@/lib/explorer-context";
import EgoGraph from "@/components/wiki/EgoGraph";

type View = "article" | "data" | "graph";

/**
 * /wiki/<title>: one record of the metadata graph as a Wikipedia article (server/wiki.py
 * writes every page from the graph + schema.yaml). Three views of the same record:
 *   Article  the Wikipedia view: lead, infobox, sections, references, categories
 *   Data     the DBpedia / Wikidata view: every statement, property by property
 *   Graph    the statements drawn around the record
 * Links inside the markdown are plain /wiki/ paths, so they route in-app; ?redlink=1 marks a
 * thing the model defines but the data doesn't have yet, and #cite-n a reference.
 */
export default function Wiki() {
  const params = useParams();
  const [search, setSearch] = useSearchParams();
  const location = useLocation();
  const navigate = useNavigate();
  const { datasetId, setHighlight } = useExplorer();
  const dataset = search.get("dataset") || datasetId;
  const raw = params["*"] || "Main_Page";
  const title = safeDecode(raw);
  const view = (search.get("view") as View) || "article";
  const [page, setPage] = useState<WikiPage | null>(null);
  const [err, setErr] = useState<string | null>(null);
  const redirectedFrom = (location.state as { from?: string } | null)?.from ?? page?.redirected_from ?? null;

  useEffect(() => {
    if (!dataset) return;
    let live = true;
    setErr(null);
    getWikiPage(title, dataset)
      .then((p) => {
        if (!live) return;
        setPage(p);
        // show the canonical title in the address bar, as Wikipedia does after a redirect
        if (p.kind !== "missing" && p.kind !== "special" && wikiHref(p.title) !== `/wiki/${raw}`) {
          navigate(wikiHref(p.title) + location.search, { replace: true, state: { from: p.redirected_from ?? undefined } });
        }
      })
      .catch((e) => live && setErr(String(e.message ?? e)));
    return () => { live = false; };
  }, [title, dataset]);

  useEffect(() => { if (page) document.title = `${page.title} · ProtoGraph wiki`; }, [page]);
  useEffect(() => { window.scrollTo(0, 0); }, [title]);

  const setView = (v: View) => {
    const n = new URLSearchParams(search);
    if (v === "article") n.delete("view"); else n.set("view", v);
    setSearch(n, { replace: true });
  };

  const showOnGraph = () => {
    if (!page?.node) return;
    setHighlight({ label: page.title, ids: [page.node] });
    navigate("/");
  };

  return (
    <main className="mt-5 grid grid-cols-1 gap-5 lg:grid-cols-[170px_minmax(0,1fr)]">
      <aside className="flex flex-col gap-4 text-sm">
        <SideGroup title="Navigation">
          <SideLink to={wikiHref("Main Page")} icon={<BookOpen size={13} />}>Main page</SideLink>
          <SideLink to={wikiHref("Special:AllPages")} icon={<Link2 size={13} />}>All pages</SideLink>
          <SideLink to={wikiHref("Special:Random")} icon={<Shuffle size={13} />}>Random page</SideLink>
          <SideLink to={wikiHref("Special:ModelCoverage")} icon={<ClipboardCheck size={13} />}>Model coverage</SideLink>
        </SideGroup>
        {page && page.kind !== "main" && page.kind !== "special" && page.kind !== "missing" && (
          <SideGroup title="Tools">
            <SideLink to={wikiHref(`Special:WhatLinksHere/${page.title}`)} icon={<Link2 size={13} />}>
              What links here{page.links_here ? ` (${page.links_here})` : ""}
            </SideLink>
            {page.doc && (
              <SideLink to={`/doc?doc=${encodeURIComponent(page.doc)}&dataset=${encodeURIComponent(page.dataset)}`}
                icon={<FileText size={13} />}>View source</SideLink>
            )}
            {page.node && (
              <button onClick={showOnGraph} className="flex items-center gap-1.5 text-left text-muted hover:text-ink">
                <Network size={13} /> Show in Explorer
              </button>
            )}
          </SideGroup>
        )}
        <div className="font-mono text-[10.5px] leading-relaxed text-muted">
          Generated from the metadata graph and the semantic model. Nothing here is edited by hand.
        </div>
      </aside>

      <section className="min-w-0">
        <div className="mb-3 flex flex-wrap items-end justify-between gap-3 border-b border-line">
          <div className="flex gap-1">
            <Tab active={view === "article"} onClick={() => setView("article")}>Article</Tab>
            {page && page.statements.length > 0 && <Tab active={view === "data"} onClick={() => setView("data")}>Data</Tab>}
            {page?.graph && <Tab active={view === "graph"} onClick={() => setView("graph")}>Graph</Tab>}
          </div>
          <SearchBox dataset={dataset} />
        </div>

        {!dataset && <div className="card text-sm text-muted">Pick a dataset to open its wiki.</div>}
        {err && <div className="card text-sm text-red-400">Couldn't load “{title}”: {err}</div>}
        {!page && !err && dataset && <div className="card text-sm text-muted">Loading {title}…</div>}
        {page && (
          <article className="card wiki">
            <h1 className="font-title text-[1.75rem] font-semibold leading-tight">
              {page.ns && <span className="text-muted">{page.ns}:</span>}
              {page.ns ? page.title.slice(page.ns.length + 1) : page.title}
            </h1>
            <div className="mt-1 border-b border-line pb-2 text-[12px] text-muted">
              <span className="italic">From ProtoGraph, the {page.dataset} wiki</span>
              {page.short && <div className="mt-0.5 not-italic text-ink/80">{page.short}</div>}
              {redirectedFrom && <div className="mt-0.5">(Redirected from <span className="font-mono">{redirectedFrom}</span>)</div>}
            </div>
            {view === "article" && <Article page={page} />}
            {view === "data" && <DataView page={page} />}
            {view === "graph" && page.graph && <div className="mt-4"><EgoGraph graph={page.graph} /></div>}
          </article>
        )}
      </section>
    </main>
  );
}

function safeDecode(s: string): string {
  try { return decodeURIComponent(s); } catch { return s; }
}

// ───────────────────────── markdown with in-app links ─────────────────────────

function Md({ md, inline = false }: { md: string; inline?: boolean }) {
  return (
    <ReactMarkdown
      remarkPlugins={[remarkGfm]}
      components={{
        a: ({ href = "", children }) => {
          if (href.startsWith("/wiki/")) {
            const red = href.includes("redlink=1");
            return (
              <Link to={href.replace(/\?redlink=1$/, "")} className={red ? "wiki-red" : "wiki-link"}
                title={red ? "Defined in the model, not in the data yet" : undefined}>{children}</Link>
            );
          }
          if (href.startsWith("#cite-")) return <sup><a href={href} className="wiki-link">{children}</a></sup>;
          if (href.startsWith("#")) return <a href={href} className="wiki-link">{children}</a>;
          return (
            <a href={href} target="_blank" rel="noreferrer" className="wiki-link inline-flex items-center gap-0.5">
              {children}<ExternalLink size={10} />
            </a>
          );
        },
        ...(inline ? { p: ({ children }) => <>{children}</> } : {}),
      }}
    >
      {md}
    </ReactMarkdown>
  );
}

// ───────────────────────── the article view (Wikipedia) ─────────────────────────

function Article({ page }: { page: WikiPage }) {
  const toc = useMemo(() => {
    const items = [...(page.body ? [{ id: "content", heading: page.body.heading }] : []),
      ...page.sections.filter((s) => s.heading)];
    if (page.references.length) items.push({ id: "references", heading: "References" });
    return items;
  }, [page]);

  return (
    <div className="mt-3 flow-root">
      {page.hatnotes.map((h, i) => (
        <div key={i} className="mb-2 border-l-2 border-line pl-3 text-[13px] italic text-muted"><Md md={h} inline /></div>
      ))}
      {page.banners.map((b, i) => (
        <div key={i} className={clsx("mb-3 rounded-md border px-3 py-2 text-[13px]",
          b.kind === "proposed" ? "border-bad/40 bg-bad/5" : "border-warn/50 bg-warn/5")}>
          <div className="wiki-banner"><Md md={b.md} /></div>
        </div>
      ))}
      {page.infobox && <Infobox box={page.infobox} />}
      <div className="answer-md doc-md text-[14px]"><Md md={page.lead} /></div>
      {toc.length >= 3 && (
        <nav className="my-3 inline-block rounded-md border border-line bg-surface-2 px-4 py-2 text-[13px]" aria-label="Contents">
          <div className="caption mb-1">Contents</div>
          <ol className="list-decimal pl-5">
            {toc.map((t) => <li key={t.id}><a href={`#${t.id}`} className="wiki-link">{t.heading}</a></li>)}
          </ol>
        </nav>
      )}
      {page.body && (
        <WikiSection id="content" heading={page.body.heading}>
          <div className="answer-md doc-md text-[13.5px]"><Md md={page.body.md} /></div>
        </WikiSection>
      )}
      {page.sections.map((s) => (
        <WikiSection key={s.id + s.heading} id={s.id} heading={s.heading}>
          <div className="answer-md doc-md text-[13.5px]"><Md md={s.md} /></div>
        </WikiSection>
      ))}
      {page.references.length > 0 && (
        <WikiSection id="references" heading="References">
          <ol className="list-decimal pl-6 text-[12.5px] text-muted">
            {page.references.map((r) => (
              <li key={r.n} id={`cite-${r.n}`} className="target:text-ink"><Md md={r.text} inline /></li>
            ))}
          </ol>
        </WikiSection>
      )}
      {page.categories.length > 0 && (
        <div className="clear-both mt-6 rounded-md border border-line bg-surface-2 px-3 py-2 text-[12.5px]">
          <Link to={wikiHref("Special:AllPages")} className="wiki-link">Categories</Link>:{" "}
          {page.categories.map((c, i) => (
            <span key={c.title}>
              {i > 0 && <span className="mx-1.5 text-muted">|</span>}
              <Link to={wikiHref(c.title)} className="wiki-link">{c.label}</Link>
            </span>
          ))}
        </div>
      )}
    </div>
  );
}

function WikiSection({ id, heading, children }: { id: string; heading: string; children: ReactNode }) {
  return (
    <section id={id} className="mt-5 scroll-mt-4">
      {heading && <h2 className="mb-2 border-b border-line pb-1 font-title text-[1.2rem] font-semibold">{heading}</h2>}
      {children}
    </section>
  );
}

function Infobox({ box }: { box: NonNullable<WikiPage["infobox"]> }) {
  return (
    <table className="mb-3 w-full border-collapse rounded-md border border-line bg-surface-2 text-[12.5px] sm:float-right sm:ml-5 sm:w-72">
      <caption className="border border-b-0 border-line bg-surface-2 px-3 pt-2 text-left">
        <div className="font-title text-[15px] font-semibold leading-snug [overflow-wrap:anywhere]">{box.title}</div>
        <div className="pb-1.5 text-[11.5px] text-muted"><Md md={box.subtitle} inline /></div>
      </caption>
      <tbody>
        {box.rows.map((r, i) => (
          <tr key={i} className="border-t border-line align-top">
            <th scope="row" className="w-[42%] px-3 py-1.5 text-left font-medium text-muted">{r.label}</th>
            <td className="px-3 py-1.5 [overflow-wrap:anywhere]"><Md md={r.value} inline />{r.ref && <Md md={r.ref} inline />}</td>
          </tr>
        ))}
      </tbody>
    </table>
  );
}

// ───────────────────────── the data view (DBpedia / Wikidata) ─────────────────────────

/** Every statement about the record, the way a DBpedia resource page lists them: one row per
 *  property, inverse statements as "is <property> of" (the record is their object). */
function DataView({ page }: { page: WikiPage }) {
  const propName = (href: string | null, fallback: string) =>
    href ? safeDecode(href.split("/wiki/Property:")[1] ?? "") || fallback : fallback;
  return (
    <div className="mt-3">
      <div className="mb-3 text-[13px] text-muted">
        About: <span className="text-ink">{page.title}</span>
        {page.cls && <> · An entity of type <Link to={wikiHref(`Class:${page.cls}`)} className="wiki-link">pg:{page.cls}</Link></>}
        {" "}· the statements this page is written from, with their sources.
      </div>
      <table className="w-full border-collapse text-[13px]">
        <thead>
          <tr className="border-b border-line text-left">
            <th className="w-[34%] px-2 py-1.5 font-mono text-[11px] font-normal uppercase tracking-wider text-muted">Property</th>
            <th className="px-2 py-1.5 font-mono text-[11px] font-normal uppercase tracking-wider text-muted">Value</th>
          </tr>
        </thead>
        <tbody>
          <tr className="border-b border-line/60 align-top">
            <td className="px-2 py-1.5 font-mono text-[12px] text-muted">rdfs:label</td>
            <td className="px-2 py-1.5">{page.title}</td>
          </tr>
          {page.short && (
            <tr className="border-b border-line/60 align-top">
              <td className="px-2 py-1.5 font-mono text-[12px] text-muted">rdfs:comment</td>
              <td className="px-2 py-1.5">{page.short}</td>
            </tr>
          )}
          {page.statements.map((s, i) => {
            const name = s.property === "instance of" ? "rdf:type" : `pg:${propName(s.href, s.property.replace(/ /g, "_"))}`;
            return (
              <tr key={i} className="border-b border-line/60 align-top">
                <td className="px-2 py-1.5 font-mono text-[12px]">
                  {s.inverse && <span className="text-muted">is </span>}
                  {s.href ? <Link to={s.href} className="wiki-link">{name}</Link> : <span className="text-muted">{name}</span>}
                  {s.inverse && <span className="text-muted"> of</span>}
                  <div className="font-sans text-[11px] text-muted">{s.property}</div>
                </td>
                <td className="px-2 py-1.5">
                  <ul className="flex flex-col gap-0.5">
                    {s.values.map((v, j) => (
                      <li key={j} className="[overflow-wrap:anywhere]"><Md md={v.md} inline />{v.ref && <Md md={v.ref} inline />}</li>
                    ))}
                  </ul>
                </td>
              </tr>
            );
          })}
        </tbody>
      </table>
      {page.references.length > 0 && (
        <ol className="mt-4 list-decimal pl-6 text-[12px] text-muted">
          {page.references.map((r) => <li key={r.n} id={`cite-${r.n}`}><Md md={r.text} inline /></li>)}
        </ol>
      )}
    </div>
  );
}

// ───────────────────────── chrome ─────────────────────────

function Tab({ active, onClick, children }: { active: boolean; onClick: () => void; children: ReactNode }) {
  return (
    <button onClick={onClick}
      className={clsx("-mb-px border-b-2 px-3 py-1.5 text-sm", active ? "border-ink text-ink" : "border-transparent text-muted hover:text-ink")}>
      {children}
    </button>
  );
}

function SideGroup({ title, children }: { title: string; children: ReactNode }) {
  return (
    <div>
      <div className="caption mb-1.5">{title}</div>
      <div className="flex flex-col gap-1">{children}</div>
    </div>
  );
}

function SideLink({ to, icon, children }: { to: string; icon: ReactNode; children: ReactNode }) {
  return <Link to={to} className="flex items-center gap-1.5 text-muted hover:text-ink">{icon}{children}</Link>;
}

/** Wikipedia's search box: suggestions as you type, Enter goes to the best match (or the
 *  search results page when nothing matches). */
function SearchBox({ dataset }: { dataset: string }) {
  const [q, setQ] = useState("");
  const [hits, setHits] = useState<WikiHit[]>([]);
  const [open, setOpen] = useState(false);
  const navigate = useNavigate();
  const box = useRef<HTMLDivElement>(null);

  useEffect(() => {
    if (!q.trim() || !dataset) { setHits([]); return; }
    let live = true;
    const t = setTimeout(() => {
      searchWiki(q, dataset).then((r) => live && setHits(r.results)).catch(() => live && setHits([]));
    }, 150);
    return () => { live = false; clearTimeout(t); };
  }, [q, dataset]);

  useEffect(() => {
    const close = (e: MouseEvent) => { if (box.current && !box.current.contains(e.target as Node)) setOpen(false); };
    document.addEventListener("mousedown", close);
    return () => document.removeEventListener("mousedown", close);
  }, []);

  const go = (title: string) => { setOpen(false); setQ(""); navigate(wikiHref(title)); };

  return (
    <div ref={box} className="relative mb-1.5 w-full sm:w-72">
      <form onSubmit={(e) => { e.preventDefault(); if (q.trim()) go(hits[0]?.title ?? `Special:Search/${q.trim()}`); }}>
        <label className="flex items-center gap-2 rounded-md border border-line bg-bg px-2.5 py-1.5 text-sm focus-within:border-muted/60">
          <Search size={13} className="text-muted" />
          <input value={q} onChange={(e) => { setQ(e.target.value); setOpen(true); }} onFocus={() => setOpen(true)}
            placeholder="Search the wiki" aria-label="Search the wiki"
            className="w-full bg-transparent text-ink placeholder:text-muted focus:outline-none" />
        </label>
      </form>
      {open && hits.length > 0 && (
        <ul className="absolute right-0 z-20 mt-1 w-full overflow-hidden rounded-md border border-line bg-surface shadow-xl">
          {hits.map((h) => (
            <li key={h.title}>
              <button onClick={() => go(h.title)} className="flex w-full flex-col px-3 py-1.5 text-left hover:bg-surface-2">
                <span className="text-sm text-ink [overflow-wrap:anywhere]">{h.title}</span>
                <span className="text-[11px] text-muted">{h.note}</span>
              </button>
            </li>
          ))}
          <li>
            <button onClick={() => go(`Special:Search/${q.trim()}`)}
              className="flex w-full items-center gap-1.5 border-t border-line px-3 py-1.5 text-left text-[12px] text-muted hover:bg-surface-2">
              <Dices size={12} /> Search for pages containing “{q.trim()}”
            </button>
          </li>
        </ul>
      )}
    </div>
  );
}
