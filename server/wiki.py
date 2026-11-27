"""
The wiki: every record in a dataset's metadata graph as a page, the way Wikipedia and
Wikidata present one body of knowledge two ways.

Wikidata is the graph: items with directed, referenced statements. Wikipedia is a view of
the same items for reading: a lead sentence, an infobox, sections, links on the first
mention of anything that has its own page, categories at the foot. Nothing here is written
by hand or by a model: every page is generated from the graph (build_metadata_graph.py) and
the semantic model (datasets/schema/schema.yaml), so the wiki, the graph and retrieval can
never disagree about what exists or how it connects.

Namespaces, as Wikipedia has them:
  (main)      one page per record: chats, files, users, teams, agents, tools, techniques...
  Category:   topics (taxonomy terms and tags) and document types; taxonomies are the roots
  Class:      a class of the model (Wikidata's class items): properties, relations, instances
  Property:   a relation or a property (Wikidata's property pages): domain, range, usage
  Glossary:   an agreed meaning; its synonyms redirect to it, its "not" is a hatnote
  Rule:       a derived relation (knows_about...), computed on read
  Special:    AllPages, WhatLinksHere/<title>, Random, Search, ModelCoverage (how well the
              graph matches the model: fill rates, observed cardinality, what's undeclared)

Conventions kept from Wikipedia:
  - titles are human labels (the class's page.title property); duplicates get a
    parenthetical qualifier, and the bare label becomes a disambiguation page
  - node ids, doc files, slugs and glossary synonyms are redirects ("Redirected from ...")
  - a word links to its page on its FIRST mention only, never to the page it is on;
    identifiers (user-NN, file names, ATT&CK ids) link anywhere, ordinary-word names
    (an agent called "Editor") only where the page is linked to that record in the graph
  - statements carry numbered references: the export table or file each one comes from,
    and whether an LLM assigned it (taxonomy terms)
  - red links: things the model defines that the data doesn't have yet (proposed classes
    and relations)

  GET /api/wiki/page?dataset=&title=     one page (resolves redirects and disambiguation)
  GET /api/wiki/search?dataset=&q=       title search (Wikipedia's search box)
"""
from __future__ import annotations

import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from urllib.parse import quote

from fastapi import APIRouter, Query

import agent_loop as A
import schema_model as SM

router = APIRouter(prefix="/api/wiki", tags=["wiki"])

MAIN = "Main Page"
NAMESPACES = ("Category", "Class", "Property", "Glossary", "Rule", "Special")
LIST_CAP = 50         # items shown per section before "and N more" (hubs: a topic on 500 chats)
EGO_CAP = 40          # neighbours drawn in the page's graph view
BODY_HEADING = {"Chat": "Transcript", "File": "Document text", "Agent": "Definition", "Step": "Definition",
                "Tool": "Definition", "User": "Activity", "Catalog": "Listing"}
NOTE_PROPS = ("started", "uploaded_on", "doc_type", "name", "created_on")   # the "— note" after a listed link
PROTECTED = ("Agent Hub", "Open WebUI")    # names that contain a glossary word but aren't it
DOC_REF = re.compile(r"\[?\b((?:chat|file|agent|tool|step|person|catalog)-[\w.-]+?\.md)\b\]?")
_CACHE: Dict[str, "Wiki"] = {}


# ───────────────────────── small helpers ─────────────────────────

def href(title: str, red: bool = False) -> str:
    return "/wiki/" + quote(norm(title), safe=":") + ("?redlink=1" if red else "")


def esc(text: str) -> str:
    return str(text).replace("[", "\\[").replace("]", "\\]")


def link(title: str, text: Optional[str] = None, red: bool = False) -> str:
    return f"[{esc(text if text is not None else title)}]({href(title, red)})"


def plural(word: str) -> str:
    w = word.lower()
    if w.endswith(("s", "x", "ch", "sh")):
        return w + "es"
    if w.endswith("y") and w[-2:-1] not in "aeiou":
        return w[:-1] + "ies"
    return w + "s"


def article(word: str) -> str:
    w = word.lower()
    if w.startswith(("user", "uni", "use", "eu", "one")):      # sounds like a consonant
        return "a"
    return "an" if w[:1] in "aeiou" else "a"


def norm(title: str) -> str:
    """The URL key of a title. Spaces and underscores are one character in a URL (as on
    Wikipedia), but here titles can hold real underscores (file names, property names), so
    pages are looked up by this key instead of by turning underscores back into spaces."""
    return title.replace(" ", "_").strip("_")


def human(name: str) -> str:
    return str(name).replace("_", " ")


def slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", str(text).lower()).strip("-")


def join_and(parts: List[str]) -> str:
    return parts[0] if len(parts) == 1 else ", ".join(parts[:-1]) + " and " + parts[-1]


def fmt_value(pd: dict, name: str, v) -> str:
    """A property value as text (links are added by the caller)."""
    s = str(v)
    if name == "size_bytes" and s.isdigit():
        n = int(s)
        for unit in ("bytes", "KB", "MB", "GB"):
            if n < 1024 or unit == "GB":
                return f"{n:.0f} {unit}" if unit == "bytes" else f"{n:.1f} {unit}"
            n /= 1024
    if pd.get("type") == "boolean":
        return "yes" if s.lower() in ("true", "1", "yes") else "no"
    return s


class Refs:
    """A page's numbered references: each distinct source once, cited as [n]."""

    def __init__(self):
        self.items: List[str] = []

    def cite(self, text: Optional[str]) -> str:
        if not text:
            return ""
        if text not in self.items:
            self.items.append(text)
        n = self.items.index(text) + 1
        return f"[\\[{n}\\]](#cite-{n})"

    def out(self) -> List[dict]:
        return [{"n": i + 1, "text": t} for i, t in enumerate(self.items)]


# ───────────────────────── the wiki over one dataset ─────────────────────────

class Wiki:
    """Everything a page needs, built once per (graph file, schema file) version."""

    def __init__(self, L: dict, schema: dict):
        self.L, self.S, self.G = L, schema, L["G"]
        self.classes = schema.get("classes") or {}
        self.relations = schema.get("relations") or {}
        self.taxonomies = schema.get("taxonomies") or {}
        self.glossary = schema.get("glossary") or {}
        self.rules = schema.get("rules") or {}
        self.export = L["graph_ds"].id.split("~")[0]
        docs = L["chunk_ds"].docs_dir or L["graph_ds"].docs_dir
        self.docs_dir: Optional[Path] = Path(docs) if docs else None
        self._statements()
        self._titles()
        self._categories()
        self._redirects()
        self._rule_pairs = {r: self._derive(d) for r, d in self.rules.items()}
        self._surfaces()

    # ── statements (Wikidata's model: subject, property, object) ──
    def T(self, n: str) -> str:
        return self.G.nodes[n].get("entity_type") or ""

    def _statements(self):
        """Directed statements from the edges. Graphs built before the edges carried
        `statements` get each relation's direction from the schema's from/to classes."""
        self.out: Dict[str, List[Tuple[str, str]]] = defaultdict(list)
        self.inc: Dict[str, List[Tuple[str, str]]] = defaultdict(list)
        for u, v, d in self.G.edges(data=True):
            st = json.loads(d.get("statements") or "null")
            if not st:
                st = []
                for rel in (d.get("keywords") or "").split(","):
                    rd = self.relations.get(rel) or {}
                    f, t = SM.expand(self.S, SM._list(rd.get("from"))), SM.expand(self.S, SM._list(rd.get("to")))
                    st.append([v, rel, u] if self.T(v) in f and self.T(u) in t and not
                              (self.T(u) in f and self.T(v) in t) else [u, rel, v])
            for s, rel, o in st:
                self.out[s].append((rel, o))
                self.inc[o].append((rel, s))

    def rel_label(self, rel: str, inverse: bool) -> str:
        d = self.relations.get(rel) or {}
        return (d.get("inverse") if inverse else d.get("label")) or (f"{human(rel)} (inverse)" if inverse else human(rel))

    # ── titles ──
    def label(self, n: str) -> str:
        d = self.G.nodes[n]
        page = (self.classes.get(self.T(n)) or {}).get("page") or {}
        v = d.get(page.get("title") or "") if page.get("title") else None
        if v not in (None, ""):
            return (page.get("title_format") or "{}").format(v)
        s = re.sub(r"^[A-Z][A-Za-z]*: ", "", n)
        return re.sub(r" \[[0-9a-f]{6,}\]$", "", s)

    def _titles(self):
        """One unique title per item; a shared label gets "(class)" and, if that still
        collides, the node's short id. The bare label then becomes a disambiguation page."""
        self.title_of: Dict[str, str] = {}
        self.node_of: Dict[str, str] = {}
        groups = defaultdict(list)
        for n in self.G:
            if self.T(n) != "Topic":
                groups[self.label(n)].append(n)
        self.disambig: Dict[str, List[str]] = {}
        for lab, ns in groups.items():
            if len(ns) == 1:
                self.title_of[ns[0]] = lab
                continue
            self.disambig[lab] = ns
            by_cls = Counter(self.T(n) for n in ns)
            for n in ns:
                t = f"{lab} ({self.T(n).lower()})"
                if by_cls[self.T(n)] > 1:
                    m = re.search(r"\[([0-9a-f]{6,})\]$", n)
                    t = f"{lab} ({self.T(n).lower()} {m.group(1) if m else len(self.title_of)})"
                self.title_of[n] = t
        self.node_of = {t: n for n, t in self.title_of.items()}

    # ── categories: topic terms and tags, document types, taxonomy roots ──
    def _categories(self):
        self.cats: Dict[str, dict] = {}           # title -> {term, kind, taxonomies, node, parent, desc}
        topic_nodes = {self.G.nodes[n].get("name") or n.split(": ", 1)[-1]: n for n in self.G if self.T(n) == "Topic"}
        for tax, td in self.taxonomies.items():
            kind = "doc_type" if tax == "doc_types" else "topic"
            root = f"Category:{tax}"
            self.cats.setdefault(root, {"term": tax, "kind": "root", "taxonomies": [tax], "node": None,
                                        "parent": None, "desc": td.get("description") or ""})
            for term, d, parent in SM._walk_terms(td.get("terms") or {}):
                title = f"Category:{term}"
                if kind == "doc_type" and (term in topic_nodes or any(
                        term in SM.term_parents(self.S, t) for t in self.taxonomies if t != tax)):
                    title = f"Category:{term} (document type)"
                c = self.cats.setdefault(title, {"term": term, "kind": kind, "taxonomies": [], "node": None,
                                                 "parent": None, "desc": ""})
                c["taxonomies"].append(tax)
                c["desc"] = c["desc"] or d.get("description") or ""
                c["parent"] = c["parent"] or (f"Category:{parent}" if parent else root)
                c.setdefault("aliases", []).extend(SM._list(d.get("aliases")))
                if kind == "topic" and term in topic_nodes:
                    c["node"] = topic_nodes[term]
        for term, n in topic_nodes.items():          # tags that aren't taxonomy terms still have pages
            c = self.cats.setdefault(f"Category:{term}", {"term": term, "kind": "topic", "taxonomies": [],
                                                          "node": None, "parent": None, "desc": ""})
            c["node"] = n
        self.cat_of_topic = {c["node"]: t for t, c in self.cats.items() if c.get("node")}
        self.doc_type_cat = {c["term"]: t for t, c in self.cats.items() if c["kind"] == "doc_type"}

    def cat_members(self, title: str) -> List[str]:
        c = self.cats[title]
        if c["kind"] == "doc_type":
            return [n for n in self.G if self.G.nodes[n].get("doc_type") == c["term"]]
        if c.get("node"):
            return [s for rel, s in self.inc[c["node"]] if rel == "about"]
        return []

    # ── redirects ──
    def _redirects(self):
        self.redirects: Dict[str, str] = {}

        def add(src: str, dst: str):
            if src and src != dst and src not in self.node_of and src not in self.cats:
                self.redirects.setdefault(src, dst)
        for n, t in self.title_of.items():
            d = self.G.nodes[n]
            add(n, t)                                   # the node id (what retrieval and Ping use)
            if d.get("file_path"):
                add(d["file_path"], t)                  # chat-<id>.md, the doc Ping links to
            if d.get("slug"):
                add(d["slug"], t)
            if self.T(n) == "User":
                add(f"User:{n}", t)
        for n, t in self.cat_of_topic.items():
            add(n, t)
        for t, c in self.cats.items():
            for a in c.get("aliases") or []:
                add(f"Category:{a}", t)
        for term, d in self.glossary.items():
            for syn in SM._list((d or {}).get("synonyms")):
                add(f"Glossary:{syn}", f"Glossary:{term}")

    # ── rules (derived relations), computed on read ──
    def _derive(self, rule: dict) -> List[Tuple[str, str]]:
        starts = [n for n in self.G if self.T(n) in SM.descendants(self.S, rule.get("from", ""))]
        goal = SM.descendants(self.S, rule.get("to", ""))
        pairs = set()
        for s in starts:
            for path in rule.get("via") or []:
                frontier = {s}
                for rel in path:
                    frontier = {o for x in frontier for r, o in self.out[x] if r == rel}
                pairs |= {(s, o) for o in frontier if self.T(o) in goal}
        return sorted(pairs)

    # ── what can be linked from prose ──
    def _surfaces(self):
        """(surface, target title, case-sensitive, scoped). Identifiers link anywhere;
        a name that is an ordinary word links only where the page is connected to it."""
        S = []
        for n, t in self.title_of.items():
            d, cls = self.G.nodes[n], self.T(n)
            if cls == "User":
                S.append((n, t, True, False))
            for key in ("filename", "technique_id", "model_id"):
                if d.get(key):
                    S.append((d[key], t, True, False))
            if cls in ("Team", "Agent", "Tool", "Step", "Skill") and d.get("name"):
                S.append((d["name"], t, True, " " not in d["name"] and "-" not in d["name"]))
        for term, d in self.glossary.items():
            for s in [term] + SM._list((d or {}).get("synonyms")):
                S.append((s, f"Glossary:{term}", False, False))
        # product names hold glossary words ("agent" in "Agent Hub"): matched first (longest
        # wins), and left unlinked
        S += [(p, None, False, False) for p in PROTECTED]
        self.surfaces = sorted({s for s in S if len(s[0]) >= 3}, key=lambda s: -len(s[0]))

    # ── page index ──
    def all_titles(self) -> Dict[str, str]:
        """title -> namespace label, for search and Special:AllPages."""
        out = {MAIN: "Main"}
        out.update({t: self.T(n) for n, t in self.title_of.items()})
        out.update({t: "Category" for t in self.cats})
        out.update({f"Class:{c}": "Class" for c in self.classes})
        props = {p for c in self.classes for p in ((self.classes[c] or {}).get("properties") or {})}
        out.update({f"Property:{p}": "Property" for p in set(self.relations) | props})
        out.update({f"Glossary:{g}": "Glossary" for g in self.glossary})
        out.update({f"Rule:{r}": "Rule" for r in self.rules})
        return out

    def exists(self, title: str) -> bool:
        return title in self.all_titles()

    def node_link(self, n: str, text: Optional[str] = None) -> str:
        if self.T(n) == "Topic":
            return link(self.cat_of_topic.get(n, f"Category:{n}"), text or self.label(n))
        return link(self.title_of[n], text or self.title_of[n])

    def class_link(self, c: str, text: Optional[str] = None) -> str:
        proposed = (self.classes.get(c) or {}).get("status") == "proposed"
        return link(f"Class:{c}", text or c, red=proposed)

    def prop_link(self, p: str, text: Optional[str] = None) -> str:
        proposed = (self.relations.get(p) or {}).get("status") == "proposed"
        return link(f"Property:{p}", text or human(p), red=proposed)

    def note(self, n: str) -> str:
        d = self.G.nodes[n]
        bits = [self.T(n).lower()]
        for k in NOTE_PROPS:
            if d.get(k) and str(d[k]) != self.title_of.get(n):
                bits.append(str(d[k]))
                break
        return " · ".join(bits)

    def doc_text(self, n: str) -> Optional[str]:
        fp = self.G.nodes[n].get("file_path")
        if not fp or not self.docs_dir:
            return None
        f = self.docs_dir / fp
        return f.read_text(encoding="utf-8", errors="replace") if f.is_file() else None

    def connected(self, n: str) -> set:
        return {o for _, o in self.out[n]} | {s for _, s in self.inc[n]}

    # ── prose: link the first mention of anything with a page ──
    def autolink(self, md: str, page_title: str, page_node: Optional[str]) -> str:
        near = self.connected(page_node) if page_node else set()
        near_titles = {self.title_of.get(x) for x in near}
        entries = [s for s in self.surfaces if s[1] != page_title and (not s[3] or s[1] in near_titles or s[1] is None)]
        by_lower = defaultdict(list)
        for e in entries:
            by_lower[e[0].lower()].append(e)
        rx = re.compile(r"(?<![\w@/.\-])(" + "|".join(re.escape(e[0]) for e in entries) + r")(?![\w\-]|\.\w)",
                        re.I) if entries else None
        used = set()
        doc_title = {self.G.nodes[n].get("file_path"): t for n, t in self.title_of.items() if self.G.nodes[n].get("file_path")}

        def docref(m):
            t = doc_title.get(m.group(1))
            return f"({link(t)})" if t else m.group(0)

        def sub(m):
            text = m.group(1)
            for surf, target, cs, _ in by_lower.get(text.lower(), []):
                if target is None:
                    return text
                if (cs and text != surf) or target in used:
                    continue
                used.add(target)
                return link(target, text)
            return text

        out, fence = [], False
        for line in md.splitlines():
            if line.lstrip().startswith(("```", "~~~")):
                fence = not fence
                out.append(line)
                continue
            if fence or line.lstrip().startswith("#"):
                out.append(line)
                continue
            line = DOC_REF.sub(docref, line)
            parts = re.split(r"(`[^`]*`|\[[^\]]*\]\([^)]*\)|https?://\S+)", line)
            for i in range(0, len(parts), 2):
                if rx:
                    parts[i] = rx.sub(sub, parts[i])
            out.append("".join(parts))
        return "\n".join(out)


def wiki(dataset: Optional[str]) -> Wiki:
    L = A._layers(dataset)
    graph_file = L["graph_ds"].storage / SM.GRAPH_FILE
    key = f"{graph_file}|{L['mtime']}|{SM.SCHEMA_PATH.stat().st_mtime}"
    W = _CACHE.get(L["graph_ds"].id)
    if not W or W.key != key:
        W = Wiki(L, SM.load()[0])
        W.key = key
        _CACHE[L["graph_ds"].id] = W
    return W


# ───────────────────────── pages ─────────────────────────

def _page(title: str, kind: str, **kw) -> dict:
    base = {"title": title, "kind": kind, "ns": title.split(":", 1)[0] if ":" in title and
            title.split(":", 1)[0] in NAMESPACES else "", "hatnotes": [], "banners": [], "lead": "",
            "infobox": None, "sections": [], "body": None, "categories": [], "references": [],
            "statements": [], "graph": None, "links_here": 0, "doc": None}
    base.update(kw)
    return base


def _list_items(W: Wiki, nodes: List[str], more_href: Optional[str] = None) -> str:
    nodes = sorted(set(nodes), key=lambda n: W.title_of.get(n, n).lower())
    lines = [f"- {W.node_link(n)} — {W.note(n)}" for n in nodes[:LIST_CAP]]
    if len(nodes) > LIST_CAP:
        rest = len(nodes) - LIST_CAP
        lines.append(f"- … and {rest} more" + (f" ([see all]({more_href}))" if more_href else ""))
    return "\n".join(lines)


def item_page(W: Wiki, n: str) -> dict:
    title, cls = W.title_of[n], W.T(n)
    d, cd = W.G.nodes[n], W.classes.get(cls) or {}
    props = SM.class_properties(W.S, cls)
    page_cfg = cd.get("page") or {}
    refs = Refs()
    record_ref = f"Record: `{cd.get('source') or cls}` in export {W.export}"

    def prop_ref(p: str) -> str:
        pd = props.get(p) or {}
        tax = W.taxonomies.get(pd.get("taxonomy") or "")
        extra = " (assigned by an LLM: tag_docs.py)" if tax and tax.get("assigned_by") == "llm" else ""
        return refs.cite(f"`{pd.get('source')}`{extra}" if pd.get("source") else record_ref)

    def rel_ref(rel: str) -> str:
        src = (W.relations.get(rel) or {}).get("source")
        return refs.cite(f"`{src}`" if src else None)

    linked_by_label = {W.label(x): x for x in W.connected(n) if W.T(x) != "Topic"}

    def prop_value_md(p: str) -> str:
        pd, v = props.get(p) or {}, d.get(p)
        if pd.get("taxonomy") == "doc_types" and v in W.doc_type_cat:
            return link(W.doc_type_cat[v], str(v))
        if str(v) in linked_by_label and p != page_cfg.get("title"):
            shown.add(linked_by_label[str(v)])          # a team named on the user: link it, no second row
            return W.node_link(linked_by_label[str(v)])
        return esc(fmt_value(pd, p, v))

    out_by, inc_by = defaultdict(list), defaultdict(list)
    for rel, o in W.out[n]:
        out_by[rel].append(o)
    for rel, s in W.inc[n]:
        inc_by[rel].append(s)

    shown: set = set()
    lead = _lead(W, n, title, cls, props, page_cfg, out_by, inc_by, prop_value_md)
    shown.clear()

    # hatnote: a glossary term this page's class is easily confused with (agent vs a C2 agent)
    hat = []
    for term, gd in W.glossary.items():
        if (gd or {}).get("not") and term.lower() == cls.lower():
            not_ = gd["not"].rstrip(".")
            hat.append(f"This page is about {article(cls)} {cls.lower()} in the sense of the glossary. Not to be confused with "
                       f"{not_[:1].lower() + not_[1:]}. See " + link("Glossary:" + term, term + " (glossary)") + ".")

    # infobox: the class's properties in schema order, then the compact relations
    rows = []
    for p, pd in props.items():
        if d.get(p) in (None, "") or p == page_cfg.get("title"):
            continue
        rows.append({"label": human(p).capitalize(), "value": prop_value_md(p), "ref": prop_ref(p)})
    for inverse, rel, ts in [(True, r, t) for r, t in inc_by.items()] + [(False, r, t) for r, t in out_by.items()]:
        if rel in ("about", "lists") or len(ts) > 3 or set(ts) <= shown:
            continue
        rows.append({"label": W.rel_label(rel, inverse).capitalize(),
                     "value": ", ".join(W.node_link(t) for t in ts), "ref": rel_ref(rel)})
    if cls == "Technique" and d.get("technique_id"):
        tid = str(d["technique_id"]).replace(".", "/")
        rows.append({"label": "ATT&CK", "value": f"[attack.mitre.org](https://attack.mitre.org/techniques/{tid}/)",
                     "ref": ""})
    chain = [cls] + sorted(SM.ancestors(W.S, cls), key=lambda c: len(SM.ancestors(W.S, c)), reverse=True)
    infobox = {"title": title, "subtitle": " · ".join(W.class_link(c) for c in chain), "rows": rows}

    # sections: one per relation and direction (topics become categories, catalogs "see also")
    sections = []
    body_md = W.doc_text(n)
    if body_md:
        body_md = re.sub(r"^\s*#\s+.*\n", "", body_md, count=1)
        body = {"heading": BODY_HEADING.get(cls, "Content"), "md": W.autolink(body_md, title, n)}
    else:
        body = None
    for inverse, by in ((False, out_by), (True, inc_by)):
        for rel, ts in by.items():
            if rel == "about" or (rel == "lists" and inverse):
                continue
            label = W.rel_label(rel, inverse)
            sections.append({"id": slug(label), "heading": f"{label.capitalize()} ({len(set(ts))})",
                             "md": f"{W.prop_link(rel, label)}{rel_ref(rel)}:\n\n" +
                                   _list_items(W, ts, href(f"Special:WhatLinksHere/{title}") if inverse else None)})
    see_also = [s for rel, s in W.inc[n] if rel == "lists"]
    if see_also:
        sections.append({"id": "see-also", "heading": "See also", "md": "\n".join(f"- {W.node_link(s)}" for s in see_also)})

    cats = [{"title": W.cat_of_topic[o], "label": W.cats[W.cat_of_topic[o]]["term"]}
            for rel, o in W.out[n] if rel == "about" and o in W.cat_of_topic]
    if d.get("doc_type") in W.doc_type_cat:
        t = W.doc_type_cat[d["doc_type"]]
        cats.append({"title": t, "label": t.split(":", 1)[1]})
    cats.append({"title": f"Class:{cls}", "label": f"{plural(cls).capitalize()} (class)"})
    about_ref = rel_ref("about") if any(r == "about" for r, _ in W.out[n]) else ""

    # the Wikidata view: every statement, with its reference
    statements = [{"property": "instance of", "href": href(f"Class:{cls}"), "inverse": False,
                   "values": [{"md": W.class_link(cls), "ref": refs.cite(record_ref)}]}]
    for p in props:
        if d.get(p) not in (None, ""):
            statements.append({"property": human(p), "href": href(f"Property:{p}"), "inverse": False,
                               "values": [{"md": prop_value_md(p), "ref": prop_ref(p)}]})
    for inverse, by in ((False, out_by), (True, inc_by)):
        for rel, ts in by.items():
            statements.append({"property": W.rel_label(rel, inverse), "href": href(f"Property:{rel}"),
                               "inverse": inverse,
                               "values": [{"md": W.node_link(t), "ref": rel_ref(rel)} for t in sorted(set(ts), key=lambda t: W.label(t))]})
    statements.append({"property": "item id", "href": None, "inverse": False,
                       "values": [{"md": f"`{n}`", "ref": ""}] + ([{"md": f"`{d['file_path']}`", "ref": ""}] if d.get("file_path") else [])})

    # maintenance banner: where this record breaks the model (Special:ModelCoverage, one record's share)
    banners = []
    problems = record_issues(W, n)
    if problems:
        what = f"This {cls.lower()} "
        see = f"See {link('Special:ModelCoverage', 'model coverage')}."
        md = (what + problems[0] + ". " + see if len(problems) == 1 else
              what + "doesn't match the semantic model:\n\n" + "\n".join(f"- It {x}." for x in problems) + "\n\n" + see)
        banners.append({"kind": "maintenance", "md": md})
        cats.append({"title": "Special:ModelCoverage", "label": "Records that don't match the model"})

    return _page(title, "item", cls=cls, short=short_description(W, n), hatnotes=hat, banners=banners, lead=lead, infobox=infobox, sections=sections, body=body,
                 categories=cats, categories_ref=about_ref, references=refs.out(), statements=statements,
                 graph=ego(W, n), links_here=len(W.inc[n]), doc=d.get("file_path") or None, node=n)


def _lead(W: Wiki, n: str, title: str, cls: str, props: dict, page_cfg: dict, out_by: dict, inc_by: dict,
          prop_value_md) -> str:
    """The lead sentence, from the class's page.lead list, the way Wikipedia opens an
    article: "**X** is a <defining term> <class> <passive phrases>, that <verb phrases>."

    A statement read from its object end ("uploaded by", "attached to") describes the noun
    directly; one read from its subject end ("opened", "uses") is a verb, so it goes after
    "that" (or "who" for an Actor). A property with a phrase ("on {}") attaches to the clause
    before it; a taxonomy-backed property becomes the defining adjective ("a runbook file")."""
    adj = ""
    passive: List[list] = []        # [separator before it, text]: " " reads onto the noun, ", " is apposition
    active: List[list] = []
    last = None
    for item in page_cfg.get("lead") or []:
        inverse, name = str(item).startswith("^"), str(item).lstrip("^")
        if name in props:
            if W.G.nodes[n].get(name) in (None, ""):
                continue
            pd = props[name]
            if pd.get("taxonomy") and not adj:
                adj = prop_value_md(name)
                continue
            text = (pd.get("phrase") or human(name) + " {}").format(prop_value_md(name))
            if last is not None:
                last[-1][1] += " " + text
            else:
                passive.append([" ", text])
                last = passive
            continue
        targets = sorted(set((inc_by if inverse else out_by).get(name) or []), key=lambda t: W.label(t).lower())
        if not targets:
            continue
        label = W.rel_label(name, inverse)
        if len(targets) <= 3:
            what = join_and([W.node_link(t) for t in targets])
        else:
            cl = Counter(W.T(t) for t in targets).most_common(1)[0][0]
            what = f"[{len(targets)} {plural(cl)}](#{slug(label)})"
        if inverse and not label.startswith("has "):
            # "uploaded by X" reads straight onto the noun; "topic of X" needs a comma
            sep = " " if not passive and label.split()[0].endswith("ed") else ", "
            passive.append([sep, f"{label} {what}"])
            last = passive
        elif label.startswith(("member of", "forked from")):
            passive.append([", ", f"{label} {what}"])
            last = passive
        else:
            active.append(["", f"{label} {what}"])
            last = active
    head_word = adj.split("](")[0].lstrip("[") if adj else cls
    lead = f"**{esc(title)}** is {article(head_word)} " + (f"{adj} " if adj else "") + W.class_link(cls, cls.lower())
    lead += "".join(sep + text for sep, text in passive)
    if active:
        who = "who" if cls == "User" else "that"
        lead += ("," if passive and passive[-1][0] == ", " else "") + f" {who} " + join_and([t for _, t in active])
    lead += "."
    if cls == "Technique":
        lead += " It is a technique from the MITRE ATT&CK knowledge base."
    return lead


def short_description(W: Wiki, n: str) -> str:
    """Wikipedia's short description (Wikidata's description): the line under the title.
    A Hub item's own tagline (the line under its doc's title), else class and key date."""
    cls = W.T(n)
    if cls in ("Agent", "Step", "Tool"):
        text = W.doc_text(n) or ""
        for line in text.splitlines()[1:]:
            line = line.strip()
            if line and not line.startswith(("#", "Tags:")):
                return line[:200]
    note = W.note(n)
    return note[:1].upper() + note[1:]


def ego(W: Wiki, n: str) -> dict:
    """The page's one-hop neighbourhood: the same statements, drawn."""
    edges, seen = [], set()
    for inverse, pairs in ((False, W.out[n]), (True, W.inc[n])):
        for rel, o in pairs:
            if (o, rel, inverse) in seen:
                continue
            seen.add((o, rel, inverse))
            edges.append({"node": o, "rel": rel, "label": W.rel_label(rel, inverse), "inverse": inverse})
    edges.sort(key=lambda e: (e["rel"], e["inverse"], W.label(e["node"]).lower()))
    shown = edges[:EGO_CAP]

    def gnode(x: str) -> dict:
        t = W.cat_of_topic.get(x) if W.T(x) == "Topic" else W.title_of.get(x)
        return {"id": x, "title": t, "label": W.label(x), "cls": W.T(x),
                "group": _group(W, W.T(x)), "degree": len(W.out[x]) + len(W.inc[x])}
    return {"center": gnode(n), "edges": [{**e, "node": gnode(e["node"])} for e in shown],
            "hidden": len(edges) - len(shown)}


def _group(W: Wiki, cls: str) -> str:
    """The top abstract class (Actor, Activity, Artifact, Capability, Concept), for colour."""
    anc = SM.ancestors(W.S, cls)
    tops = [c for c in anc if not (W.classes.get(c) or {}).get("parent")]
    return tops[0] if tops else cls


def category_page(W: Wiki, title: str) -> dict:
    c = W.cats[title]
    refs = Refs()
    term = c["term"]
    taxes = c["taxonomies"]
    banners, sections = [], []
    if c["kind"] == "root":
        td = W.taxonomies[term]
        lead = (f"**{esc(term)}** is a taxonomy of the semantic model: {td.get('description') or ''} "
                f"It applies to {join_and([W.class_link(x) for x in td.get('applies_to') or []])}, "
                f"and its terms are assigned by {'an LLM (tag_docs.py)' if td.get('assigned_by', 'llm') == 'llm' else 'the record author'}"
                + (f", up to {td['max_per_record']} per record" if td.get("max_per_record") else "") + ".")
        subs = [t for t, x in W.cats.items() if x.get("parent") == title]
        sections.append({"id": "subcategories", "heading": f"Subcategories ({len(subs)})",
                         "md": "\n".join(f"- {link(t, W.cats[t]['term'])} ({len(W.cat_members(t))})" for t in sorted(subs))})
        if td.get("rejected"):
            sections.append({"id": "rejected", "heading": "Rejected terms",
                             "md": "Proposed for this taxonomy and turned down: " + ", ".join(f"*{esc(r)}*" for r in td["rejected"]) + "."})
        return _page(title, "category", lead=lead, sections=sections, categories=[], references=[])

    tax_links = join_and([link(f"Category:{t}", t) for t in taxes]) if taxes else ""
    what = "of document type" if c["kind"] == "doc_type" else "about"
    desc = c["desc"].rstrip(".")
    lead = f"This category holds the records {what} **{esc(term)}**" + (f": {esc(desc)}." if desc else ".")
    if taxes:
        td = W.taxonomies[taxes[0]]
        who = "an LLM (tag_docs.py)" if td.get("assigned_by", "llm") == "llm" else "the record author"
        src = "`tags.json` _doc_types" if c["kind"] == "doc_type" else "`tags.json`; Agent Hub manifest tags"
        lead += f" It is a term in the {tax_links} taxonomy, assigned by {who}." + refs.cite(f"{src}, assigned by {who}")
    else:
        banners.append({"kind": "maintenance",
                        "md": "This tag is **not a term in any taxonomy** of the semantic model: it came from a record's "
                              "own tags (Open WebUI chat tags or an Agent Hub manifest). Review it under "
                              "Prospector › Semantic model › Suggestions, to approve it as a term or merge it into one."})
    subs = sorted(t for t, x in W.cats.items() if x.get("parent") == title)
    if subs:
        sections.append({"id": "subcategories", "heading": f"Subcategories ({len(subs)})",
                         "md": "\n".join(f"- {link(t, W.cats[t]['term'])} ({len(W.cat_members(t))})" for t in subs)})
    members = W.cat_members(title)
    by_cls = defaultdict(list)
    for m in members:
        by_cls[W.T(m)].append(m)
    if members:
        sections.append({"id": "pages", "heading": f"Pages in category “{term}” ({len(members)})",
                         "md": "\n\n".join(f"**{W.class_link(k, plural(k).capitalize())}**\n\n{_list_items(W, v)}"
                                           for k, v in sorted(by_cls.items()))})
    else:
        sections.append({"id": "pages", "heading": "Pages in category",
                         "md": "*This category currently contains no pages.*"
                               + (" Its subcategories hold the records: a group term only organises." if subs else "")})
    # derived relations that end on this topic (who knows about it, which teams work on it)
    node = c.get("node")
    for r, rd in W.rules.items():
        pairs = [s for s, o in W._rule_pairs.get(r, []) if o == node] if node else []
        if not pairs:
            continue
        via = " or ".join(" → ".join(W.prop_link(x) for x in p) for p in rd.get("via") or [])
        sections.append({"id": slug(r), "heading": f"{human(r).capitalize()} ({len(pairs)})",
                         "md": f"*Derived by {link(f'Rule:{r}')}: {via}"
                               + (" (a proposed rule, computed on read)" if rd.get("status") == "proposed" else "") + ".*\n\n"
                               + _list_items(W, pairs)})
    cats = []
    if c.get("parent"):
        cats.append({"title": c["parent"], "label": c["parent"].split(":", 1)[1]})
    cats += [{"title": f"Category:{t}", "label": t} for t in taxes if f"Category:{t}" != c.get("parent")]
    page = _page(title, "category", lead=lead, banners=banners, sections=sections, categories=cats,
                 references=refs.out(), links_here=len(members))
    if node:
        page["graph"] = ego(W, node)
        page["node"] = node
    return page


def class_page(W: Wiki, c: str) -> dict:
    cd = W.classes[c] or {}
    title = f"Class:{c}"
    refs = Refs()
    parent = cd.get("parent")
    subs = sorted(x for x, xd in W.classes.items() if (xd or {}).get("parent") == c)
    inst = [n for n in W.G if W.T(n) in SM.descendants(W.S, c)]
    banners = []
    if cd.get("status") == "proposed":
        banners.append({"kind": "proposed", "md": "This class is **proposed**: the model defines it, but the graph build "
                                                  "doesn't produce it yet, so links to it are red."})
    lead = f"**{c}** is {'an abstract' if cd.get('abstract') else 'a'} class in the {link(MAIN, 'semantic model')}"
    lead += (f", a subclass of {W.class_link(parent)}" if parent else "") + f". {esc(cd.get('description') or '')}"
    rows = [{"label": "Subclass of", "value": W.class_link(parent) if parent else "—", "ref": ""}]
    if subs:
        rows.append({"label": "Subclasses", "value": ", ".join(W.class_link(s) for s in subs), "ref": ""})
    for k in ("key", "source", "status"):
        if cd.get(k):
            rows.append({"label": k.capitalize(), "value": esc(cd[k]), "ref": ""})
    rows.append({"label": "Instances", "value": str(len(inst)), "ref": ""})
    if (cd.get("page") or {}).get("title"):
        rows.append({"label": "Pages titled by", "value": W.prop_link(cd["page"]["title"]), "ref": ""})
    sections = []
    props = SM.class_properties(W.S, c)
    if props:
        tbl = ["| Property | Type | Description | Source |", "|---|---|---|---|"]
        for p, pd in props.items():
            tax = pd.get("taxonomy")
            typ = pd.get("type", "string") + (" (" + link("Category:" + tax, tax) + ")" if tax else "")
            inh = " *(from " + W.class_link(pd["defined_on"]) + ")*" if pd.get("defined_on") != c else ""
            tbl.append(f"| {W.prop_link(p)}{inh} | {typ} | {esc(pd.get('description') or '')} | `{pd.get('source') or ''}` |")
        sections.append({"id": "properties", "heading": "Properties", "md": "\n".join(tbl)})
    mine = SM.descendants(W.S, c) | SM.ancestors(W.S, c)
    as_s = [(r, d) for r, d in W.relations.items() if mine & SM.expand(W.S, SM._list((d or {}).get("from")))]
    as_o = [(r, d) for r, d in W.relations.items() if mine & SM.expand(W.S, SM._list((d or {}).get("to")))]
    if as_s or as_o:
        md = []
        if as_s:
            md += ["**As subject**", "", "| Relation | Object |", "|---|---|"] + [
                f"| {W.prop_link(r, W.rel_label(r, False))} | {', '.join(W.class_link(x) for x in SM._list(d.get('to')))} |" for r, d in as_s] + [""]
        if as_o:
            md += ["**As object**", "", "| Relation | Subject |", "|---|---|"] + [
                f"| {W.prop_link(r, W.rel_label(r, True))} | {', '.join(W.class_link(x) for x in SM._list(d.get('from')))} |" for r, d in as_o]
        sections.append({"id": "relations", "heading": "Relations", "md": "\n".join(md)})
    for term, gd in W.glossary.items():
        if term.lower() == c.lower():
            sections.append({"id": "glossary", "heading": "Meaning", "md": f"See {link(f'Glossary:{term}', f'{term} (glossary)')}: "
                                                                             f"{esc((gd or {}).get('definition') or '')}"})
    if inst:
        sections.append({"id": "instances", "heading": f"Instances ({len(inst)})", "md": _list_items(W, inst)})
    if not cd.get("abstract") and (inst or cd.get("status") == "implemented"):
        sections.append({"id": "coverage", "heading": "Coverage",
                         "md": f"How this export's {plural(c.lower())} match the model: what's filled, how many links each "
                               f"has against the declared cardinality, and what the model doesn't declare. "
                               f"All classes: {link('Special:ModelCoverage', 'model coverage')}.\n\n"
                               + (coverage_class_md(W, c) or "*No instances.*")})
    cats = [{"title": f"Class:{parent}", "label": f"{parent} (class)"}] if parent else []
    return _page(title, "class", banners=banners, lead=lead, infobox={"title": c, "subtitle": "class", "rows": rows},
                 sections=sections, categories=cats, references=refs.out())


def property_page(W: Wiki, p: str) -> dict:
    title = f"Property:{p}"
    rd = W.relations.get(p)
    if rd is not None:
        st = [(s, o) for s in W.out for rel, o in W.out[s] if rel == p]
        banners = [{"kind": "proposed", "md": "This relation is **proposed**: the model defines it, but no record has it yet."}] \
            if rd.get("status") == "proposed" else []
        frm, to = SM._list(rd.get("from")), SM._list(rd.get("to"))
        lead = (f"**{human(p)}** is a relation in the {link(MAIN, 'semantic model')}: "
                f"{join_and([W.class_link(x) for x in frm])} *{W.rel_label(p, False)}* {join_and([W.class_link(x) for x in to])}. "
                f"Read from the other end it is *{W.rel_label(p, True)}*.")
        rows = [{"label": "Label", "value": esc(W.rel_label(p, False)), "ref": ""},
                {"label": "Inverse", "value": esc(W.rel_label(p, True)), "ref": ""},
                {"label": "Domain (from)", "value": ", ".join(W.class_link(x) for x in frm), "ref": ""},
                {"label": "Range (to)", "value": ", ".join(W.class_link(x) for x in to), "ref": ""},
                {"label": "Source", "value": f"`{rd.get('source') or '—'}`", "ref": ""},
                {"label": "Status", "value": esc(rd.get("status") or "—"), "ref": ""},
                {"label": "Statements", "value": str(len(st)), "ref": ""}]
        tbl = ["| Subject | Object |", "|---|---|"] + [f"| {W.node_link(s)} | {W.node_link(o)} |" for s, o in
                                                        sorted(st, key=lambda x: W.label(x[0]))[:LIST_CAP]]
        more = f"\n\n… and {len(st) - LIST_CAP} more." if len(st) > LIST_CAP else ""
        sections = [{"id": "statements", "heading": f"Statements ({len(st)})", "md": ("\n".join(tbl) + more) if st else "*No statements yet.*"}]
        return _page(title, "property", banners=banners, lead=lead, infobox={"title": human(p), "subtitle": "relation", "rows": rows},
                     sections=sections)
    owners = {c: (W.classes[c].get("properties") or {})[p] for c in W.classes if p in ((W.classes[c] or {}).get("properties") or {})}
    vals = Counter(str(W.G.nodes[n][p]) for n in W.G if W.G.nodes[n].get(p) not in (None, ""))
    lead = f"**{human(p)}** is a property in the {link(MAIN, 'semantic model')}, recorded on {join_and([W.class_link(c) for c in owners])} records."
    tbl = ["| Class | Type | Description | Source |", "|---|---|---|---|"] + [
        f"| {W.class_link(c)} | {d.get('type', 'string')} | {esc(d.get('description') or '')} | `{d.get('source') or ''}` |" for c, d in owners.items()]
    sections = [{"id": "classes", "heading": "Defined on", "md": "\n".join(tbl)}]
    if vals:
        tax = next((d.get("taxonomy") for d in owners.values() if d.get("taxonomy")), None)
        sections.append({"id": "values", "heading": "Values", "md": "\n".join(
            f"- {link(W.doc_type_cat[v], v) if tax == 'doc_types' and v in W.doc_type_cat else esc(v)} ({k})"
            for v, k in vals.most_common(LIST_CAP))})
    return _page(title, "property", lead=lead, sections=sections,
                 infobox={"title": human(p), "subtitle": "property", "rows": [{"label": "Records with a value", "value": str(sum(vals.values())), "ref": ""}]})


def glossary_page(W: Wiki, term: str) -> dict:
    gd = W.glossary[term] or {}
    title = f"Glossary:{term}"
    lead = f"**{esc(term)}** — {esc(gd.get('definition') or '')}"
    sections = []
    syn = SM._list(gd.get("synonyms"))
    if syn:
        sections.append({"id": "also-called", "heading": "Also called",
                         "md": ", ".join(f"*{esc(s)}*" for s in syn) + " (these redirect here)."})
    if gd.get("not"):
        sections.append({"id": "not", "heading": "Not to be confused with", "md": esc(gd["not"])})
    if term.capitalize() in W.classes or term in W.classes:
        c = term.capitalize() if term.capitalize() in W.classes else term
        sections.append({"id": "class", "heading": "In the model", "md": f"The class {W.class_link(c)} holds these records."})
    if gd.get("used_by"):
        sections.append({"id": "used-by", "heading": "Used by", "md": "\n".join(f"- {esc(u)}" for u in SM._list(gd["used_by"]))})
    return _page(title, "glossary", lead=lead, sections=sections, categories=[])


def rule_page(W: Wiki, r: str) -> dict:
    rd = W.rules[r] or {}
    title = f"Rule:{r}"
    pairs = W._rule_pairs.get(r, [])
    via = " or ".join(" → ".join(W.prop_link(x) for x in p) for p in rd.get("via") or [])
    lead = (f"**{human(r)}** is a derived relation in the {link(MAIN, 'semantic model')}: {esc(rd.get('description') or '')} "
            f"It links {W.class_link(rd.get('from', ''))} to {W.class_link(rd.get('to', ''))} by following {via}.")
    banners = [{"kind": "proposed", "md": "A **proposed** rule: no build step stores it, so the wiki computes it from the graph on read."}] \
        if rd.get("status") == "proposed" else []
    tbl = ["| From | To |", "|---|---|"] + [f"| {W.node_link(s)} | {W.node_link(o)} |" for s, o in pairs[:LIST_CAP * 2]]
    sections = [{"id": "results", "heading": f"Results ({len(pairs)})", "md": "\n".join(tbl) if pairs else "*Nothing follows yet.*"}]
    return _page(title, "rule", banners=banners, lead=lead, sections=sections)


def main_page(W: Wiki) -> dict:
    counts = Counter(W.T(n) for n in W.G)

    def tree(c: str, depth: int = 0) -> List[str]:
        n = sum(counts[x] for x in SM.descendants(W.S, c))
        lines = [f"{'  ' * depth}- {W.class_link(c)} ({n})"]
        for s in sorted(x for x, xd in W.classes.items() if (xd or {}).get("parent") == c):
            lines += tree(s, depth + 1)
        return lines

    roots = sorted(c for c, cd in W.classes.items() if not (cd or {}).get("parent"))
    cls_md = "\n".join(line for r in roots for line in tree(r))

    def term_tree(parent: str, depth: int = 0) -> List[str]:
        out = []
        for t in sorted(x for x, c in W.cats.items() if c.get("parent") == parent):
            out.append(f"{'  ' * depth}- {link(t, W.cats[t]['term'])} ({len(W.cat_members(t))})")
            out += term_tree(t, depth + 1)
        return out
    sections = [{"id": "classes", "heading": "Browse by class", "md": cls_md}]
    for tax in W.taxonomies:
        sections.append({"id": slug(tax), "heading": f"Browse by {human(tax)}",
                         "md": f"{link(f'Category:{tax}', human(tax))}\n\n" + "\n".join(term_tree(f"Category:{tax}"))})
    loose = sorted(t for t, c in W.cats.items() if c["kind"] == "topic" and not c["taxonomies"])
    if loose:
        sections.append({"id": "tags", "heading": f"Tags outside the taxonomies ({len(loose)})",
                         "md": ", ".join(f"{link(t, W.cats[t]['term'])} ({len(W.cat_members(t))})" for t in loose)})
    props = sorted({p for c in W.classes for p in ((W.classes[c] or {}).get("properties") or {})})
    sections.append({"id": "ontology", "heading": "The model", "md": "\n".join([
        "**Relations:** " + ", ".join(W.prop_link(r) for r in W.relations),
        "", "**Properties:** " + ", ".join(W.prop_link(p) for p in props),
        "", "**Rules:** " + ", ".join(link(f"Rule:{r}", human(r)) for r in W.rules),
        "", "**Glossary:** " + ", ".join(link(f"Glossary:{g}", g) for g in W.glossary),
        "", f"**{link('Special:ModelCoverage', 'Model coverage')}:** how well this export matches the model."])})
    lead = (f"**{esc(W.S.get('name') or 'Semantic model')}** (version {W.S.get('version')}). "
            f"{esc(W.S.get('description') or '')}\n\nEvery page here is generated from export *{W.export}*: "
            f"{len(W.title_of)} records, {len(W.cats)} categories, {sum(len(v) for v in W.out.values())} statements. "
            "The graph, retrieval and this wiki read the same records, so a page and a graph node are one thing seen two ways.")
    return _page(MAIN, "main", lead=lead, sections=sections)


def disambiguation_page(W: Wiki, label: str) -> dict:
    ns = W.disambig[label]
    return _page(label, "disambiguation", lead=f"**{esc(label)}** may refer to:",
                 sections=[{"id": "pages", "heading": "", "md": _list_items(W, ns)}],
                 categories=[{"title": "Special:AllPages", "label": "Disambiguation pages"}])


# ───────────────────────── model coverage (DBpedia's mapping statistics) ─────────────────────────

SYSTEM_FIELDS = {"entity_id", "entity_type", "description", "source_id", "file_path"}   # LightRAG's own


def _card(lo: int, hi: int) -> str:
    """Observed min..max as a cardinality: 1, 0..1, 1..N, 0..N."""
    m = "1" if hi <= 1 else "N"
    return "1" if (lo >= 1 and m == "1") else f"{min(lo, 1)}..{m}"


def coverage(W: Wiki) -> dict:
    """How well the graph matches the semantic model, measured from the data: instance
    counts, property fill, observed relation cardinality, and everything the graph holds
    that the model doesn't declare. Computed once per Wiki (graph + schema version)."""
    if getattr(W, "_coverage", None):
        return W._coverage
    S, G = W.S, W.G
    by_cls: Dict[str, List[str]] = defaultdict(list)
    for n in G:
        by_cls[W.T(n)].append(n)
    llm_tax = {t for t, d in W.taxonomies.items() if (d or {}).get("assigned_by") == "llm"}
    classes = {}
    for c, cd in W.classes.items():
        cd = cd or {}
        if cd.get("abstract"):
            continue
        inst = by_cls.get(c, [])
        cprops = SM.class_properties(S, c)
        props = []
        for p, pd in cprops.items():
            have = {n for n in inst if str(G.nodes[n].get(p, "")).strip() not in ("", "None")}
            props.append({"name": p, "filled": len(have), "total": len(inst),
                          "missing": [n for n in inst if n not in have],
                          "llm": pd.get("taxonomy") in llm_tax,
                          "declared": str(pd["cardinality"]) if pd.get("cardinality") is not None else None,
                          "observed": ("1" if len(have) == len(inst) else "0..1") if inst else None})
            props[-1]["breaks"] = props[-1]["missing"] if props[-1]["declared"] == "1" else []
        declared = set(cprops) | SYSTEM_FIELDS
        unmapped = Counter(k for n in inst for k, v in G.nodes[n].items()
                           if k not in declared and str(v).strip() not in ("", "None"))
        classes[c] = {"instances": inst, "status": cd.get("status"), "props": props, "unmapped": unmapped}

    # relations: every declared (subject class, object class) pattern, observed per side
    edges: Counter = Counter()                           # (relation, subject class, object class) -> statements
    out_n: Dict[tuple, Counter] = defaultdict(Counter)   # (rel, sc, oc) -> subject -> statements
    in_n: Dict[tuple, Counter] = defaultdict(Counter)
    undeclared: Dict[tuple, List[tuple]] = defaultdict(list)
    for s_ in G:
        for rel, o in W.out[s_]:
            key = (rel, W.T(s_), W.T(o))
            edges[key] += 1
            out_n[key][s_] += 1
            in_n[key][o] += 1
            rd = W.relations.get(rel)
            if rd is None or W.T(s_) not in SM.expand(S, SM._list(rd.get("from"))) \
                    or W.T(o) not in SM.expand(S, SM._list(rd.get("to"))):
                undeclared[key].append((s_, o))
    relations = []
    for r, rd in W.relations.items():
        rd = rd or {}
        pats = []
        for sc in sorted(SM.expand(S, SM._list(rd.get("from")))):
            for oc in sorted(SM.expand(S, SM._list(rd.get("to")))):
                if (W.classes.get(sc) or {}).get("abstract") or (W.classes.get(oc) or {}).get("abstract"):
                    continue
                key = (r, sc, oc)
                subj, obj = by_cls.get(sc, []), by_cls.get(oc, [])
                per_s = [out_n[key].get(n, 0) for n in subj]
                per_o = [in_n[key].get(n, 0) for n in obj]
                pats.append({"from": sc, "to": oc, "edges": edges.get(key, 0), "n_from": len(subj), "n_to": len(obj),
                             "per_subject": (min(per_s), max(per_s)) if per_s else None,
                             "per_object": (min(per_o), max(per_o)) if per_o else None,
                             "lacking_subjects": [n for n in subj if not out_n[key].get(n)],
                             "lacking_objects": [n for n in obj if not in_n[key].get(n)]})
        # the declared rule holds per relation, across all its patterns: count each subject's
        # statements to any allowed object class, and each object's from any allowed subject class
        decl = rd.get("cardinality") or {}
        breaks = []
        for side, classes_, counter in (("per_subject", SM._list(rd.get("from")), out_n),
                                        ("per_object", SM._list(rd.get("to")), in_n)):
            if not decl.get(side):
                continue
            lo, hi = SM.card_bounds(str(decl[side]))
            for n in (x for cl in sorted(SM.expand(S, classes_)) for x in by_cls.get(cl, [])):
                k = sum(cnt.get(n, 0) for key, cnt in counter.items() if key[0] == r)
                if k < lo or (hi is not None and k > hi):
                    breaks.append({"side": side, "node": n, "count": k, "declared": str(decl[side])})
        relations.append({"name": r, "status": rd.get("status"), "declared": decl, "breaks": breaks,
                          "edges": sum(p["edges"] for p in pats), "patterns": pats,
                          "llm": "LLM" in (rd.get("source") or "")})

    unknown_classes = Counter(W.T(n) for n in G if W.T(n) not in W.classes)
    loose_tags = sorted(t for t, c in W.cats.items() if c["kind"] == "topic" and not c["taxonomies"])
    rejected = {x for td in W.taxonomies.values() for x in SM._list((td or {}).get("rejected"))}
    doc_terms = {term for term, _, _ in SM._walk_terms((W.taxonomies.get("doc_types") or {}).get("terms") or {})}
    bad_doc_types = Counter(G.nodes[n].get("doc_type") for n in G
                            if G.nodes[n].get("doc_type") and G.nodes[n]["doc_type"] not in doc_terms)
    W._coverage = {"classes": classes, "relations": relations, "undeclared": dict(undeclared),
                   "unknown_classes": unknown_classes, "loose_tags": loose_tags, "rejected": rejected, "bad_doc_types": bad_doc_types}
    return W._coverage


def record_issues(W: Wiki, n: str) -> List[str]:
    """Where one record breaks the model: a required property it lacks, a relation count
    outside the declared cardinality, a field the model doesn't declare, a tag that isn't a
    taxonomy term. Shown as the record's maintenance banner, as Wikipedia flags an article."""
    cv = coverage(W)
    k = cv["classes"].get(W.T(n))
    out = []
    if k:
        miss = [p["name"] for p in k["props"] if n in p["breaks"]]
        if miss:
            out.append(f"is missing {join_and([W.prop_link(p) for p in miss])}, which every {W.T(n).lower()} must have")
        extra = [f for f, v in W.G.nodes[n].items() if f in k["unmapped"] and str(v).strip() not in ("", "None")]
        if extra:
            out.append("has " + join_and([f"`{esc(f)}`" for f in extra]) + ", which the model doesn't declare")
    for r in cv["relations"]:
        for b in r["breaks"]:
            if b["node"] == n:
                label = W.rel_label(r["name"], b["side"] == "per_object")
                out.append(f"has {b['count']} *{esc(label)}* link{'s' if b['count'] != 1 else ''} where the model "
                           f"allows {b['declared']} ({W.prop_link(r['name'])})")
    for (rel, _, _), pairs in cv["undeclared"].items():
        if any(n in pr for pr in pairs):
            out.append(f"has a *{esc(rel)}* link the model doesn't allow for {plural(W.T(n).lower())}")
    loose = set(cv["loose_tags"])
    tags = [W.cat_of_topic[o] for rel, o in W.out[n] if rel == "about" and W.cat_of_topic.get(o) in loose]
    rej = [t for t in tags if W.cats[t]["term"] in cv["rejected"]]
    new = [t for t in tags if t not in rej]
    if new:
        out.append("is tagged " + join_and([link(t, W.cats[t]["term"]) for t in new]) + ", not a term in any taxonomy")
    if rej:
        out.append("is tagged " + join_and([link(t, W.cats[t]["term"]) for t in rej])
                   + ", which the taxonomy rejects as too vague")
    return out


def _few(W: Wiki, nodes: List[str], k: int = 4) -> str:
    shown = ", ".join(W.node_link(n) for n in sorted(nodes, key=lambda n: W.label(n).lower())[:k])
    return shown + (f" +{len(nodes) - k} more" if len(nodes) > k else "")


def _pct(a: int, b: int) -> str:
    return f"{a}/{b} ({round(100 * a / b)}%)" if b else "—"


def _rng(r) -> str:
    return "—" if r is None else (str(r[0]) if r[0] == r[1] else f"{r[0]}–{r[1]}")


def coverage_class_md(W: Wiki, c: str) -> str:
    """One class's coverage block: property fill, relation cardinality, unmapped fields."""
    cv = coverage(W)
    k = cv["classes"][c]
    n = len(k["instances"])
    md = []
    if k["props"]:
        md += ["| Property | Filled | Observed | Declared | Missing on |", "|---|---|---|---|---|"]
        for p in k["props"]:
            flag = " *(LLM-assigned)*" if p["llm"] else ""
            dec = (p["declared"] or "*not set*") + (f" · **{len(p['breaks'])} break it**" if p["breaks"] else "")
            md.append(f"| {W.prop_link(p['name'])}{flag} | {_pct(p['filled'], p['total'])} | {p['observed'] or '—'} | "
                      f"{dec} | {_few(W, p['missing']) if p['missing'] and n else ''} |")
        md.append("")
    rows, silent = [], defaultdict(list)
    for r in cv["relations"]:
        for pt in r["patterns"]:
            if c not in (pt["from"], pt["to"]):
                continue
            for as_s in ([True] if pt["from"] == c else []) + ([False] if pt["to"] == c else []):
                if not pt["edges"]:
                    silent[W.prop_link(r["name"], W.rel_label(r["name"], not as_s))].append(
                        W.class_link(pt["to"] if as_s else pt["from"]))
                    continue
                rng = pt["per_subject"] if as_s else pt["per_object"]
                lacking = pt["lacking_subjects"] if as_s else pt["lacking_objects"]
                other = pt["to"] if as_s else pt["from"]
                label = W.rel_label(r["name"], not as_s)
                dec = r["declared"].get("per_subject" if as_s else "per_object") or "*not set*"
                rows.append(f"| {W.prop_link(r['name'], label)} {W.class_link(other)} | {pt['edges']} | {_rng(rng)} | "
                            f"{_card(*rng) if rng and pt['edges'] else '—'} | {dec} | "
                            f"{_few(W, lacking) if lacking and pt['edges'] else ''} |")
    if rows:
        md += [f"| Relation (from each {c.lower()}) | Statements | Each has | Observed | Declared | Without it |",
               "|---|---|---|---|---|---|"] + rows + [""]
    mine = set(k["instances"])
    broken = [(r, b) for r in cv["relations"] for b in r["breaks"] if b["node"] in mine]
    broken += [(None, {"prop": p["name"], "node": x}) for p in k["props"] for x in p["breaks"]]
    if broken:
        md += ["**Breaking a declared cardinality:**", ""] + [
            (f"- {W.node_link(b['node'])}: no {W.prop_link(b['prop'])} (declared 1)" if r is None else
             f"- {W.node_link(b['node'])}: {b['count']} *{esc(W.rel_label(r['name'], b['side'] == 'per_object'))}* "
             f"(declared {b['declared']})") for r, b in broken[:LIST_CAP]] + [""]
    if silent:
        md += ["**No statements yet:** " + "; ".join(f"{k} ({', '.join(v)})" for k, v in silent.items()), ""]
    if k["unmapped"]:
        md.append("**Fields not in the model:** " + ", ".join(f"`{f}` ({v})" for f, v in k["unmapped"].most_common()))
    return "\n".join(md)


def coverage_page(W: Wiki) -> dict:
    cv = coverage(W)
    title = "Special:ModelCoverage"
    classes = cv["classes"]
    issues, gaps = [], []          # gaps: expected, explained by the model (optional, or no data yet)
    summary = ["| Class | Instances | Properties always filled | Fields not in model | Notes |", "|---|---|---|---|---|"]
    for c, k in classes.items():
        n = len(k["instances"])
        full = sum(1 for p in k["props"] if p["total"] and p["filled"] == p["total"])
        empty = [p["name"] for p in k["props"] if n and p["filled"] == 0]
        note = esc(k["status"] or "")
        if k["status"] == "implemented" and not n:
            note += " · **no instances**"
            issues.append(f"{W.class_link(c)} is marked implemented but has no instances in this export")
        if empty:
            note += " · never filled: " + ", ".join(W.prop_link(p) for p in empty)
            decl = {p["name"]: p["declared"] for p in k["props"]}
            for p in empty:
                msg = f"{W.prop_link(p)} is never filled on {W.class_link(c)} (0 of {n})"
                if decl.get(p) == "0..1":
                    gaps.append(msg + ": declared optional")
                elif decl.get(p) != "1":             # declared required: reported as a break below
                    issues.append(msg)
        summary.append(f"| [{c}](#class-{slug(c)}) | {n} | {full}/{len(k['props'])} | "
                       f"{sum(k['unmapped'].values()) or ''} | {note} |")

    for c, k in classes.items():
        for p in k["props"]:
            if p["breaks"] and p["filled"]:          # never-filled is reported above
                issues.append(f"{len(p['breaks'])} {W.class_link(c)} record(s) lack {W.prop_link(p['name'])}, "
                              f"declared required: {_few(W, p['breaks'])}")
            elif p["breaks"]:
                issues.append(f"{W.prop_link(p['name'])} on {W.class_link(c)} is declared required (1) but never filled")

    rel_md = ["| Relation | Status | Pattern | Statements | Each subject has | Each object has | Observed | Declared | Basis |",
              "|---|---|---|---|---|---|---|---|---|"]
    for r in cv["relations"]:
        live = [p for p in r["patterns"] if p["edges"]]
        pats = live or r["patterns"][:1]
        d = r["declared"]
        if r["status"] == "implemented" and not r["edges"]:
            msg = f"{W.prop_link(r['name'])} is implemented but has no statements in this export"
            if d.get("basis") in ("structural", "assumed"):
                gaps.append(msg + f": its cardinality is {d['basis']}, not observed")
            else:
                issues.append(msg)
        for side, label in (("per_subject", "subject"), ("per_object", "object")):
            bs = [b for b in r["breaks"] if b["side"] == side]
            if bs:
                issues.append(f"{len(bs)} {label}(s) break {W.prop_link(r['name'])} (declared {bs[0]['declared']} per "
                              f"{label}): " + ", ".join(f"{W.node_link(b['node'])} has {b['count']}" for b in bs[:4])
                              + (f" +{len(bs) - 4} more" if len(bs) > 4 else ""))
        dec = f"{d.get('per_subject') or '?'} → {d.get('per_object') or '?'}" if d else "*not set*"
        if r["breaks"]:
            dec += f" · **{len(r['breaks'])} break it**"
        for i, pt in enumerate(pats):
            obs = (f"{_card(*pt['per_subject'])} → {_card(*pt['per_object'])}"
                   if pt["edges"] and pt["per_subject"] and pt["per_object"] else "—")
            first = i == 0
            rel_md.append(f"| {W.prop_link(r['name']) if first else ''}{' *(LLM)*' if r['llm'] and first else ''} | "
                          f"{esc(r['status'] or '') if first else ''} | {W.class_link(pt['from'])} → {W.class_link(pt['to'])} | "
                          f"{pt['edges']} | {_rng(pt['per_subject'])} | {_rng(pt['per_object'])} | {obs} | "
                          f"{dec if first else ''} | {esc(d.get('basis') or '') if first else ''} |")
        silent = [p for p in r["patterns"] if not p["edges"] and p not in pats]
        if silent:
            rel_md.append("| | | *none:* " + ", ".join(f"{p['from']} → {p['to']}" for p in silent) + " | 0 | | | | | |")

    outside = []
    for (rel, sc, oc), pairs in sorted(cv["undeclared"].items()):
        outside.append(f"- {sc} –{esc(rel)}→ {oc}: {len(pairs)} statement{'s' if len(pairs) != 1 else ''}, e.g. "
                       + ", ".join(f"{W.node_link(a)} → {W.node_link(b)}" for a, b in pairs[:3]))
        issues.append(f"{len(pairs)} *{esc(rel)}* statement(s) from {sc} to {oc}, which the model doesn't allow")
    for t, v in cv["unknown_classes"].items():
        outside.append(f"- {v} node(s) of type `{esc(t)}`, which isn't a class in the model")
        issues.append(f"{v} node(s) of unknown type `{esc(t)}`")
    for c, k in classes.items():
        for f, v in k["unmapped"].items():
            outside.append(f"- `{esc(f)}` on {v} {W.class_link(c)} record(s): a field the model doesn't declare")
            issues.append(f"`{esc(f)}` on {W.class_link(c)} isn't declared in the model")
    for t, v in cv["bad_doc_types"].items():
        outside.append(f"- document type `{esc(t)}` on {v} file(s) isn't a term in the document-type taxonomy")
        issues.append(f"document type `{esc(t)}` isn't in the taxonomy")
    rej = [t for t in cv["loose_tags"] if W.cats[t]["term"] in cv["rejected"]]
    new = [t for t in cv["loose_tags"] if t not in rej]
    tags = lambda ts: ", ".join(f"{link(t, W.cats[t]['term'])} ({len(W.cat_members(t))})" for t in ts)
    if new:
        outside.append(f"- {len(new)} tag(s) aren't terms in any taxonomy (add them, alias them to a term, or drop "
                       f"them): " + tags(new))
        issues.append(f"{len(new)} tag(s) are outside the taxonomies")
    if rej:
        outside.append(f"- {len(rej)} tag(s) are terms the taxonomy **rejects** as too vague, still set by record "
                       f"authors (Hub tags): " + tags(rej))
        issues.append(f"{len(rej)} rejected term(s) still used as tags")

    lead = (f"How well export *{W.export}* matches the {link(MAIN, 'semantic model')} (version {W.S.get('version')}), "
            "measured from the graph, the way DBpedia publishes mapping statistics for its ontology. "
            "**Observed** cardinality is what the data does: `1` every one has exactly one, `0..1` at most one, "
            "`1..N` at least one, `0..N` any number. **Declared** is what the model requires (`cardinality` in "
            "schema.yaml); a record that breaks it is listed under Needs attention. A relation's **basis** says how "
            "its declared value is known: *observed* in the data, *structural* (the export's format guarantees it, "
            "like a single `user_id` column), or *assumed* (nothing to check against yet).")
    sections = [
        {"id": "needs-attention", "heading": f"Needs attention ({len(issues)})",
         "md": "\n".join(f"- {x}" for x in issues) or "*Nothing: the data and the model agree.*"},
        {"id": "expected-gaps", "heading": f"Expected gaps ({len(gaps)})",
         "md": "Absences the model already accounts for: optional fields nobody filled in, and relations this "
               "export has no data for.\n\n" + ("\n".join(f"- {x}" for x in gaps) or "*None.*")},
        {"id": "classes", "heading": "Classes", "md": "\n".join(summary)},
        {"id": "relations", "heading": "Relations", "md": "\n".join(rel_md) +
         "\n\n*Observed* and *Declared* read subject side → object side: `0..N → 1` means a subject can have any number, "
         "and every object has exactly one."},
        {"id": "outside-the-model", "heading": "Outside the model",
         "md": "What the graph holds that the model doesn't define: DBpedia's raw `dbp:` properties, as opposed to the "
               "mapped `dbo:` ones. LightRAG's own bookkeeping fields (" + ", ".join(f"`{f}`" for f in sorted(SYSTEM_FIELDS))
               + ") aren't counted.\n\n"
               + ("\n".join(outside) or "*Nothing: every field, type and relation in the graph is declared.*")},
    ]
    for c, k in classes.items():
        if k["instances"] or k["status"] == "implemented":
            sections.append({"id": f"class-{slug(c)}", "heading": f"{c} ({len(k['instances'])})",
                             "md": f"{W.class_link(c, 'Class:' + c)}\n\n" + (coverage_class_md(W, c) or "*No instances.*")})
    return _page(title, "special", lead=lead, sections=sections)


def special_page(W: Wiki, title: str, q: str = "") -> dict:
    name, _, arg = title.split(":", 1)[1].partition("/")
    if name == "AllPages":
        by = defaultdict(list)
        for t, ns in W.all_titles().items():
            by[ns if ns in NAMESPACES or ns == "Main" else "(main)"].append(t)
        order = ["(main)", "Category", "Class", "Property", "Glossary", "Rule", "Main"]
        md = "\n\n".join(f"**{k}**\n\n" + ", ".join(link(t) for t in sorted(by[k], key=str.lower))
                         for k in order if by.get(k))
        return _page(title, "special", lead="Every page in the wiki, by namespace.", sections=[{"id": "all", "heading": "", "md": md}])
    if name == "WhatLinksHere":
        target = resolve(W, arg)
        n = target.get("node")
        lines = []
        if n:
            for rel, s in sorted(W.inc[n], key=lambda x: (x[0], W.label(x[1]))):
                lines.append(f"- {W.node_link(s)} ({W.prop_link(rel, W.rel_label(rel, False))})")
            for rel, o in sorted(W.out[n], key=lambda x: (x[0], W.label(x[1]))):
                lines.append(f"- {W.node_link(o)} (← {W.prop_link(rel, W.rel_label(rel, True))})")
        md = "\n".join(lines) or "*No pages link here.*"
        return _page(title, "special", lead=f"The pages linked to {link(target['title'])} in the graph, in both directions.",
                     sections=[{"id": "links", "heading": "", "md": md}])
    if name == "ModelCoverage":
        return coverage_page(W)
    if name == "Search":
        hits = search_titles(W, q or arg)
        md = "\n".join(f"- {link(h['title'])} — {h['note']}" for h in hits) or "*No results.*"
        return _page(title, "special", lead=f"Results for “{esc(q or arg)}”.", sections=[{"id": "results", "heading": "", "md": md}])
    return _page(title, "missing", lead=f"There is no special page called “{esc(name)}”.")


def search_titles(W: Wiki, q: str, limit: int = 12) -> List[dict]:
    ql = q.strip().lower()
    if not ql:
        return []
    titles = W.all_titles()
    scored = []
    for t, ns in titles.items():
        tl = t.lower()
        bare = tl.split(":", 1)[1] if ":" in tl and t.split(":", 1)[0] in NAMESPACES else tl
        s = 100 if ql in (tl, bare) else 50 if bare.startswith(ql) else 20 if ql in tl else 0
        if s:
            scored.append((s, t, ns))
    for src, dst in W.redirects.items():
        if ql in src.lower() and dst in titles:
            scored.append((10, dst, titles[dst]))
    best: Dict[str, tuple] = {}
    for s, t, ns in scored:
        if t not in best or best[t][0] < s:
            best[t] = (s, ns)
    ranked = sorted(best.items(), key=lambda kv: (-kv[1][0], kv[0].lower()))[:limit]
    return [{"title": t, "ns": ns, "note": (W.note(W.node_of[t]) if t in W.node_of else ns.lower())} for t, (_, ns) in ranked]


def resolve(W: Wiki, title: str) -> dict:
    """A title (or redirect) -> the page, Wikipedia's way: exact, then a redirect, then
    case-insensitive, then a disambiguation page, else a missing page with search hits."""
    t = (title or "").strip() or MAIN
    redirected = None
    if not t.startswith("Special:"):
        pages = {norm(x): x for x in list(W.all_titles()) + list(W.disambig)}
        reds = {norm(x): x for x in W.redirects}
        k = norm(t)
        if k in pages:
            t = pages[k]
        elif k in reds:
            redirected, t = reds[k], W.redirects[reds[k]]
        else:                                          # case-insensitive, like Wikipedia's search "Go"
            lp = {key.lower(): v for key, v in pages.items()}
            lr = {key.lower(): v for key, v in reds.items()}
            if k.lower() in lp:
                t = lp[k.lower()]
            elif k.lower() in lr:
                redirected, t = lr[k.lower()], W.redirects[lr[k.lower()]]
            else:
                t = t.replace("_", " ")
    if t == MAIN:
        page = main_page(W)
    elif t.startswith("Special:"):
        page = special_page(W, t)
    elif t in W.node_of:
        page = item_page(W, W.node_of[t])
    elif t in W.cats:
        page = category_page(W, t)
    elif t.startswith("Class:") and t[6:] in W.classes:
        page = class_page(W, t[6:])
    elif t.startswith("Property:") and t in W.all_titles():
        page = property_page(W, t[9:])
    elif t.startswith("Glossary:") and t[9:] in W.glossary:
        page = glossary_page(W, t[9:])
    elif t.startswith("Rule:") and t[5:] in W.rules:
        page = rule_page(W, t[5:])
    elif t in W.disambig:
        page = disambiguation_page(W, t)
    else:
        hits = search_titles(W, t.split(":", 1)[-1])
        page = _page(t, "missing", lead=f"There is no page titled “{esc(t)}”."
                     + ("" if not hits else " Did you mean:\n\n" + "\n".join(f"- {link(h['title'])} — {h['note']}" for h in hits)))
    page["redirected_from"] = redirected
    page["dataset"] = W.L["graph_ds"].id
    return page


# ───────────────────────── routes ─────────────────────────

@router.get("/page")
def page(title: str = Query(MAIN), dataset: Optional[str] = Query(None)):
    """One wiki page. `title` can be a page title, a redirect (node id, doc file, slug,
    glossary synonym) or Special:Random."""
    W = wiki(dataset)
    if title.replace("_", " ").strip() == "Special:Random":
        title = random.choice(list(W.node_of))
    return resolve(W, title)


@router.get("/search")
def search(q: str = Query(""), dataset: Optional[str] = Query(None), limit: int = Query(12, ge=1, le=50)):
    """Title search for the wiki's search box: exact, prefix, then substring; redirects count."""
    return {"query": q, "results": search_titles(wiki(dataset), q, limit)}
