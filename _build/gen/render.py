# -*- coding: utf-8 -*-
"""Page builders."""

import html
import json
import os
import re
import datetime

from urllib.parse import quote

from . import layout as L_
from . import releases
from . import private_blog
from .blog import parse_front_matter, render_markdown, plain, word_count
from .data_core import PROFILE, FOCUS_AREAS, EDUCATION
from .data_career import CAREER
from .data_works import PAPERS, MANUSCRIPTS, PATENTS, PROJECT_PAGES, PROJECTS_INTRO
from .data_repos import REPOS, REPO_GROUPS, FINANCE, FORKS
from .data_design import DESIGN
from .layout import t, esc, url, icon, icon_solid, ui, page, abs_url

GITHUB_REPO = "https://github.com/lidongyv/"


def _private_label(lang):
    return "只我可见" if lang == "zh" else "Only me"


# --------------------------------------------------------------------------
# Small components
# --------------------------------------------------------------------------
def section_head(lang, title, level=2):
    """A plain section label. No kicker, no commentary — the content speaks."""
    return ('<div class="sec-head" data-reveal><div class="sec-head__text"><h%d>%s</h%d></div></div>'
            % (level, esc(title), level))


def tag(text, cls=""):
    return '<span class="tag%s">%s</span>' % ((" " + cls) if cls else "", esc(text))


def link_chip(href, label, icon_name="link", external=False):
    ext = ' target="_blank" rel="noopener"' if external else ""
    return ('<a class="link-chip" href="%s"%s>%s<span>%s</span>%s</a>'
            % (esc(href), ext, icon(icon_name), esc(label),
               icon("external") if external else ""))


def btn(href, label, cls="btn", icon_name="arrow", external=False, attr=""):
    ext = ' target="_blank" rel="noopener"' if external else ""
    return ('<a class="%s" href="%s"%s%s>%s<span>%s</span></a>'
            % (cls, esc(href), ext, attr, icon(icon_name) if icon_name else "", esc(label)))


def badge_for(lang, paper):
    out = []
    if "oral" in paper["badges"]:
        out.append(tag("Oral", "tag--oral"))
    if "first" in paper["badges"]:
        out.append(tag("第一作者" if lang == "zh" else "First author", "tag--first"))
    if "spotlight" in paper["badges"]:
        out.append(tag("Spotlight", "tag--first"))
    if "preprint" in paper["badges"]:
        out.append(tag("Preprint", "tag--mono"))
    if "technical report" in paper["badges"]:
        out.append(tag("Tech report", "tag--mono"))
    return "".join(out)


def authors_html(lang, authors):
    parts = []
    for name, is_me in authors:
        if is_me:
            parts.append('<span class="me">%s</span>' % esc(name))
        else:
            parts.append(esc(name))
    return ", ".join(parts)


def paper_card(lang, p, compact=False):
    venue = "%s %s" % (p["venue"], p["year"])
    links = [link_chip(p["paper"], p.get("paper_label") or "Paper", "doc", external=True)]
    if p.get("alt_paper"):
        links.append(link_chip(p["alt_paper"], p.get("alt_paper_label") or "Page", "link", external=True))
    if p.get("code"):
        links.append(link_chip(p["code"], "Code", "github", external=True))
    if p.get("project"):
        proj = p["project"]
        external = proj.startswith("http")
        links.append(link_chip(proj, t({"zh": "项目页", "en": "Project"}, lang), "link", external=external))

    body = ['<article class="card paper" data-reveal>', '<div class="card__top">']
    body.append('<div class="links" style="gap:6px">%s%s</div>' % (tag(venue, "tag--venue"), badge_for(lang, p)))
    body.append("</div>")
    body.append('<h3 class="paper__title">%s</h3>' % esc(p["title"]))
    body.append('<p class="paper__authors">%s</p>' % authors_html(lang, p["authors"]))
    if not compact:
        body.append('<dl class="paper__grid">')
        for label_zh, label_en, key in (("问题", "Problem", "problem"), ("方法", "Method", "method")):
            body.append(
                '<div class="paper__field"><dt>%s</dt><dd>%s</dd></div>'
                % (esc(label_zh if lang == "zh" else label_en), t(p[key], lang)))
        body.append("</dl>")
        body.append('<div class="paper__result">%s</div>' % t(p["result"], lang))
    body.append('<div class="card__foot"><div class="links">%s</div></div>' % "".join(links))
    body.append("</article>")
    return "".join(body)


def area_list(lang):
    """Plain keyword list of research areas — no claims, no commentary."""
    items = "".join('<span class="tag tag--area">%s</span>' % esc(t(a, lang)) for a in FOCUS_AREAS)
    return '<div class="area-list">%s</div>' % items


def career_flat(c):
    """All bullet items of a role, flattened."""
    out = []
    for sec in c.get("sections", []):
        out.extend(sec["items"])
    return out


# "两阶段 pretrain —— 从 Cosmos / VGGT …"  ->  bold the lead-in, keep the rest plain
_LEAD = re.compile(r"^([^：:—–]{2,34}?)\s*(——|—|–|：|:)\s*(\S.*)$", re.S)


def emphasise_lead(text):
    m = _LEAD.match(text)
    if not m:
        return esc(text)
    return "<b>%s</b> %s %s" % (esc(m.group(1)), esc(m.group(2)), esc(m.group(3)))


def career_sections_html(lang, c):
    parts = []
    for sec in c.get("sections", []):
        items = "".join("<li>%s</li>" % emphasise_lead(t(b, lang)) for b in sec["items"])
        parts.append('<div class="exp-sec"><h4 class="exp-sec__title">%s</h4>'
                     '<ul class="exp-list">%s</ul></div>'
                     % (esc(t(sec["label"], lang)), items))
    return "".join(parts)


def career_timeline(lang, limit=None, show_bullets=True):
    rows = []
    items = CAREER if limit is None else CAREER[:limit]
    for c in items:
        bullets = career_sections_html(lang, c) if show_bullets else ""
        tags = "".join(tag(x, "tag--mono") for x in c.get("tags", []))
        rows.append("""
      <article class="tl-item" data-reveal>
        <div class="tl-when"><b>{when}</b></div>
        <div class="tl-body">
          <h3><span class="org">{company}</span></h3>
          <div class="tl-role">{role}</div>
          <div class="tl-scope">{scope}</div>
          <p class="small" style="margin-top:10px">{summary}</p>
          {bullets}
          <div class="card__tags">{tags}</div>
        </div>
      </article>""".format(
            when=esc(t(c["when"], lang) if isinstance(c["when"], dict) else c["when"]),
            company=esc(t(c["company"], lang)),
            role=esc(t(c["role"], lang)),
            scope=esc(t(c["scope"], lang)),
            summary=t(c["summary"], lang),
            bullets=bullets,
            tags=tags,
        ))
    return '<div class="timeline">%s</div>' % "".join(rows)


def repo_card(lang, r):
    desc = t(r["desc"], lang)
    lang_tag = ('<span class="repo__lang">%s</span>' % esc(r["lang"])) if r.get("lang") not in (None, "—") else ""
    star = ""
    return """
      <div class="repo" data-kind="{kind}" data-reveal>
        <div class="repo__name">{icon}<a href="{href}" target="_blank" rel="noopener">{name}</a>{lang_tag}</div>
        <div class="repo__desc">{desc}</div>
        <div class="repo__meta"><span>{pushed}</span></div>
      </div>""".format(
        kind=r["kind"],
        icon=icon_solid("github"),
        href=esc(GITHUB_REPO + r["name"]),
        name=esc(r["name"]),
        lang_tag=lang_tag,
        desc=esc(desc),
        pushed=esc(r["pushed"]),
    )


def project_card(lang, p):
    return """
      <article class="card card--hover" data-reveal>
        <div class="card__top">
          <div class="links">{kind}{year}</div>
        </div>
        <h3><a href="{href}">{title}</a></h3>
        <p style="margin-top:10px">{desc}</p>
        <div class="card__tags">{tags}</div>
        <div class="card__foot">
          <div class="links"><a class="link-chip" href="{href}">{arrow}<span>{more}</span></a></div>
        </div>
      </article>""".format(
        kind=tag(t(p["kind"], lang), p["kind_cls"]),
        year=tag(p["year"], "tag--mono"),
        href=esc(p["href"]),
        title=esc(t(p["title"], lang)),
        desc=t(p["desc"], lang),
        tags="".join(tag(x) for x in p["tags"]),
        arrow=icon("arrow"),
        more=esc(ui("read_more", lang)),
    )


# --------------------------------------------------------------------------
# Blog data
# --------------------------------------------------------------------------
def _parse_taglist(raw):
    """Front matter tags may be a JSON-ish list or a comma separated string."""
    raw = (raw or "").strip()
    if raw.startswith("["):
        try:
            arr = json.loads(raw)
            return [str(x).strip() for x in arr if str(x).strip()]
        except Exception:
            raw = raw.strip("[]")
    out = []
    for part in raw.split(","):
        part = part.strip().strip('"').strip("'").strip()
        if part:
            out.append(part)
    return out


def load_posts(posts_dir):
    posts = []
    if not os.path.isdir(posts_dir):
        return posts
    for fn in sorted(os.listdir(posts_dir), reverse=True):
        if not fn.endswith(".md") or fn.endswith(".en.md"):
            continue
        path = os.path.join(posts_dir, fn)
        with open(path, encoding="utf-8") as fh:
            raw = fh.read()
        fm, body = parse_front_matter(raw)
        slug = fm.get("slug") or fn.rsplit(".", 1)[0]
        # no hand-written date: use the earliest moment the file existed, never
        # the build or push time
        date = fm.get("date") or ""
        if not date:
            import datetime as _dt
            st = os.stat(path)
            date = _dt.date.fromtimestamp(min(st.st_ctime, st.st_mtime)).isoformat()
        # optional English body: <slug>.en.md, front matter not required
        html_en, minutes_en = "", 0
        en_path = os.path.join(posts_dir, slug + ".en.md")
        if os.path.isfile(en_path):
            with open(en_path, encoding="utf-8") as fh:
                _fm_en, en_body = parse_front_matter(fh.read())
            html_en = render_markdown(en_body)
            minutes_en = word_count(en_body)
        posts.append({
            "slug": slug,
            "file": fn,
            "title": fm.get("title", slug),
            "title_en": fm.get("title_en", fm.get("title", slug)),
            "date": date,
            "tags": _parse_taglist(fm.get("tags", "")),
            "tags_en": _parse_taglist(fm.get("tags_en", "")),
            "summary": fm.get("summary", ""),
            "summary_en": fm.get("summary_en", fm.get("summary", "")),
            "toc": fm.get("toc", ""),
            "body_md": body,
            "html": render_markdown(body),
            "html_en": html_en,
            "minutes": word_count(body),
            "minutes_en": minutes_en,
            "plain": plain(body),
        })
    posts.sort(key=lambda p: p["date"], reverse=True)
    return posts


# --------------------------------------------------------------------------
# Pages
# --------------------------------------------------------------------------
def render_home(lang, posts):
    featured_papers = PAPERS[:3] + [p for p in PAPERS if "first" in p["badges"]]
    seen = set()
    fp = []
    for p in featured_papers:
        if p["id"] not in seen:
            seen.add(p["id"])
            fp.append(p)

    featured_repos = [r for r in REPOS if r.get("featured")][:8]

    body = """
<section class="hero">
  <div class="wrap">
    <div class="hero-grid">
      <div>
        <h1>{name}</h1>
        <p class="hero-line">{headline}</p>
        <p class="hero-lede">{lede}</p>
        <div class="status-row">
          <span class="pill">{role}</span>
          <span class="pill">{location}</span>
          <span class="pill pill--live"><span class="dot"></span>{status}</span>
        </div>
        <div class="cta-row">
          {cta_primary}
          {cta_profile}
          {cta_github}
          <button class="btn btn--ghost" type="button" data-copy="{email}">{copy_icon}<span>{copy_label}</span></button>
        </div>
      </div>
      <div class="hero-side">
        <div class="portrait"><img src="/assets/img/head.webp" alt="{name}" width="520" height="520" loading="eager"></div>
      </div>
    </div>
  </div>
</section>

<section class="section" id="focus">
  <div class="wrap">
    {focus_head}
    {focus}
  </div>
</section>

<section class="section" id="experience">
  <div class="wrap">
    {career_head}
    {career}
    <div class="cta-row" style="margin-top:28px">{career_cta}</div>
  </div>
</section>

<section class="section" id="papers">
  <div class="wrap">
    {paper_head}
    <div class="grid grid--2">{papers}</div>
    <div class="cta-row" style="margin-top:28px">{paper_cta}</div>
  </div>
</section>

<section class="section" id="notes">
  <div class="wrap">
    {blog_head}
    {blog_list}
  </div>
</section>

<section class="section" id="open-source">
  <div class="wrap">
    {repo_head}
    <div class="repo-grid">{repos}</div>
    <div class="cta-row" style="margin-top:24px">{repo_cta}</div>
  </div>
</section>

<section class="section section--tight">
  <div class="wrap">
    <div class="card" style="padding:32px" data-reveal>
      <div class="grid grid--2" style="align-items:center;gap:28px">
        <div>
          <h2 style="font-size:clamp(1.4rem,2.6vw,1.9rem)">{contact_title}</h2>
        </div>
        <div class="btn-row-inline" style="justify-content:flex-start;gap:10px">
          {contact_ctas}
        </div>
      </div>
    </div>
  </div>
</section>
""".format(
        name=esc(t(PROFILE["name"], lang)),
        headline=esc(t(PROFILE["headline"], lang)),
        lede=t(PROFILE["lede"], lang),
        status=esc(t(PROFILE["status"], lang)),
        location=esc(t(PROFILE["location"], lang)),
        role=esc(t(PROFILE["title"], lang)),
        cta_primary='<a class="btn btn--primary" href="#papers">%s<span>%s</span></a>'
                    % (icon("spark"), esc("看论文与项目" if lang == "zh" else "See papers & projects")),
        cta_github='<a class="btn" href="%s" target="_blank" rel="noopener">%s<span>GitHub</span></a>'
                   % (esc(PROFILE["github"]), icon_solid("github")),
        cta_profile='<a class="btn" href="%s">%s<span>%s</span></a>'
                    % (url(lang, "about.html"), icon("person"),
                       esc("个人资料" if lang == "zh" else "Profile")),
        email=esc(PROFILE["email"]),
        copy_icon=icon("copy"),
        copy_label=esc(ui("copy_email", lang)),
        focus_head=section_head(lang, "方向" if lang == "zh" else "Focus", level=2),
        focus=area_list(lang),
        career_head=section_head(lang, "经历" if lang == "zh" else "Experience", level=2),
        career=career_timeline(lang, limit=3, show_bullets=False),
        career_cta=btn(url(lang, "experience.html"),
                       "全部经历" if lang == "zh" else "All experience", "btn btn--ghost"),
        paper_head=section_head(lang, "论文" if lang == "zh" else "Publications", level=2),
        papers="".join(paper_card(lang, p, compact=True) for p in fp),
        paper_cta=btn(url(lang, "publications.html"),
                      "全部论文" if lang == "zh" else "All publications", "btn"),
        repo_head=section_head(lang, "开源" if lang == "zh" else "Open source", level=2),
        repos="".join(repo_card(lang, r) for r in featured_repos),
        repo_cta=btn(url(lang, "opensource.html"),
                     "全部仓库" if lang == "zh" else "All repositories", "btn btn--ghost"),
        blog_head=section_head(lang, "笔记" if lang == "zh" else "Notes", level=2),
        blog_list=blog_list_html(lang, posts, limit=3),
        contact_title=esc("联系" if lang == "zh" else "Contact"),
        contact_ctas=(btn("mailto:" + PROFILE["email"], PROFILE["email"], "btn btn--primary", "mail")
                      + btn("/resume/Lidong-Yu-Resume-Detailed-EN.pdf", ui("resume", lang), "btn", "download")),
    )

    jsonld = person_jsonld(lang)
    return page(lang, "%s · %s" % (t(PROFILE["name"], lang), t(PROFILE["title"], lang)),
                plain(t(PROFILE["lede"], lang)), "index.html", body, active="home", jsonld=jsonld)


def _strip_html(text):
    return html.unescape(" ".join(re.sub(r"<[^>]+>", " ", text).split()))


# Survey reading sites whose child pages should be listed as standalone entries.
# (site slug, subfolder, badge, Chinese tags, English tags)
SURVEY_CHILDREN = [
    ("wam-survey", "papers", "WAM",
     ["世界模型", "WAM", "论文阅读", "精读"],
     ["World models", "WAM", "Paper reading", "Deep reads"]),
    ("world-model-reading", "papers", "WM",
     ["世界模型", "论文阅读", "精读"],
     ["World models", "Paper reading", "Deep reads"]),
    ("cvpr-awards", "papers", "CVPR",
     ["CV 顶会", "论文阅读", "精读"],
     ["CV conferences", "Paper reading", "Deep reads"]),
    ("cosmos-reading", "papers", "Cosmos",
     ["世界模型", "Cosmos", "论文阅读", "精读"],
     ["World models", "Cosmos", "Paper reading", "Deep reads"]),
    ("gs-reading", "pages", "3DGS",
     ["3DGS", "论文阅读", "精读"],
     ["3DGS", "Paper reading", "Deep reads"]),
    ("vla-rl", "", "VLA",
     ["VLA", "RL", "后训练", "精读"],
     ["VLA", "RL", "Post-training", "Deep reads"]),
]


def _survey_child_rows(lang):
    """Child deep-read pages of survey sites, listed as standalone posts."""
    try:
        import design as D
        roots = D.SRC_ROOTS
        entries = {d["slug"]: d for d in D.DESIGN}
    except Exception:                                      # noqa: BLE001
        return []
    rows = []
    for slug, subdir, badge, tags_zh, tags_en in SURVEY_CHILDREN:
        d = entries.get(slug)
        if not d or not d.get("src"):
            continue
        root = roots.get(d.get("root", "design"))
        if not root:
            continue
        folder = os.path.join(root, d["src"].replace("/", os.sep),
                              subdir.replace("/", os.sep)) if subdir else os.path.join(
                                  root, d["src"].replace("/", os.sep))
        if not os.path.isdir(folder):
            continue
        for fn in sorted(os.listdir(folder)):
            if not fn.endswith(".html") or fn == "index.html":
                continue
            path = os.path.join(folder, fn)
            try:
                raw = open(path, encoding="utf-8").read()
            except OSError:
                continue
            m = re.search(r"<h1[^>]*>(.*?)</h1>", raw, re.S | re.I)
            title = _strip_html(m.group(1)) if m else fn[:-5]
            m = re.search(r'<p class="sub"[^>]*>(.*?)</p>', raw, re.S | re.I)
            summary = _strip_html(m.group(1)) if m else ""
            if not summary:
                m = re.search(r'<meta[^>]+name=["\']description["\'][^>]+content=["\']([^"\']*)', raw, re.I)
                summary = _strip_html(m.group(1)) if m else ""
            if not summary:
                summary = ("《%s》中的独立精读页：%s。" % (d.get("title", slug), title)) if lang == "zh" else \
                    "A standalone deep read from %s." % d.get("title_en", slug)
            base = re.split(r"精读笔记|精读", title, maxsplit=1)[0].strip(" ：:（(") or title
            try:
                st = os.stat(path)
                date = datetime.date.fromtimestamp(min(st.st_ctime, st.st_mtime)).isoformat()
            except OSError:
                date = ""
            rel = (subdir + "/" + fn) if subdir else fn
            rows.append({
                "date": date,
                "href": "/blog/%s/%s" % (slug, rel),
                "title": title if lang == "zh" else base + " — deep read",
                "summary": summary if lang == "zh" else
                "A standalone deep read from %s." % d.get("title_en", slug),
                "tags": " / ".join(tags_zh if lang == "zh" else tags_en),
                "minutes": None,
                "badge": badge if lang == "zh" else "中文",
                "private": False,
                "rank": 2,
            })
    return rows


def _method_wiki_rows(lang):
    """Individual method-wiki deep reads, listed like standalone blog posts."""
    folder = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "projects", "method-wiki")
    rows = []
    if not os.path.isdir(folder):
        return rows
    for fn in sorted(os.listdir(folder)):
        if not fn.endswith(".html") or fn == "index.html":
            continue
        path = os.path.join(folder, fn)
        try:
            raw = open(path, encoding="utf-8").read()
        except OSError:
            continue
        m = re.search(r"<h1[^>]*>(.*?)</h1>", raw, re.S | re.I)
        title = _strip_html(m.group(1)) if m else fn[:-5]
        m = re.search(r'<p class="sub"[^>]*>(.*?)</p>', raw, re.S | re.I)
        summary = _strip_html(m.group(1)) if m else ""
        base = title.split("精读", 1)[0].strip(" ：:") or fn[:-5]
        try:
            st = os.stat(path)
            date = datetime.date.fromtimestamp(min(st.st_ctime, st.st_mtime)).isoformat()
        except OSError:
            date = ""
        rows.append({
            "date": date,
            "href": "/blog/method-wiki/%s" % fn,
            "title": title if lang == "zh" else base + " — method deep read",
            "summary": summary if lang == "zh" else
            "Deep read of %s: paper, formulas, code, and implementation notes." % base,
            "tags": "RL / 精读 / 方法精读" if lang == "zh" else "RL / Deep reads / Methods",
            "minutes": None,
            "badge": "Wiki" if lang == "zh" else "中文",
            "private": False,
            "rank": 2,
        })
    return rows


def _blog_rows(lang, posts, include_design=True):
    """Normalise markdown posts and design subsites into one list of rows."""
    rows = []
    for p in posts:
        has_en = bool(p.get("html_en"))
        if lang == "zh":
            href, badge = "/blog/%s.html" % p["slug"], ""
        elif has_en:
            href, badge = "/en/blog/%s.html" % p["slug"], ""
        else:
            href, badge = "/blog/%s.html" % p["slug"], "中文"
        rows.append({
            "date": p["date"],
            "href": href,
            "title": p["title"] if lang == "zh" else p["title_en"],
            "summary": p["summary"] if lang == "zh" else p["summary_en"],
            "tags": " / ".join(p["tags"] if lang == "zh" else (p.get("tags_en") or p["tags"])),
            "minutes": p["minutes"] if lang == "zh" else (p.get("minutes_en") or p["minutes"]),
            "badge": badge,
            "private": bool(p.get("private")),
            "rank": 0 if p["slug"] == "wam-rl-posttraining" else 1,
        })
    if include_design:
        for d in DESIGN:
            tags = d["tags"] if lang == "zh" else (d.get("tags_en") or d["tags"])
            title = d["title"] if lang == "zh" else d["title_en"]
            is_survey = ("精读" in tags or "综述" in tags or "调研" in title or
                         "Survey" in title or "survey" in title or "研究总览" in title)
            rows.append({
                "date": d.get("date", ""),
                "href": d.get("href") or ("/blog/%s/" % d["slug"]),
                "title": d["title"] if lang == "zh" else d["title_en"],
                "summary": d["summary"] if lang == "zh" else d["summary_en"],
                "tags": " / ".join(d["tags"] if lang == "zh" else (d.get("tags_en") or d["tags"])),
                "minutes": None,
                "badge": "站" if lang == "zh" else ("中 / EN" if d.get("bilingual") else "中文"),
                "private": bool(d.get("private")),
                "rank": 0 if is_survey else 1,
            })
        rows.extend(_method_wiki_rows(lang))
        rows.extend(_survey_child_rows(lang))
    rows.sort(key=lambda r: r["date"], reverse=True)
    return rows


def _row_tags(r):
    return [x.strip() for x in r["tags"].split("/") if x.strip()]


def _tag_href(lang, tg):
    """Public URL of a tag page (Chinese tag names are percent-encoded)."""
    return url(lang, "blog/tag/%s/" % quote(tg, safe=""))


def _tag_rows(lang, posts, tg):
    rows = [r for r in _blog_rows(lang, posts)
            if not r.get("private") and tg in _row_tags(r)]
    # Tag-page ordering: survey/hub pages first, then regular articles, then
    # the child deep-read pages that hang under a survey.
    rows.sort(key=lambda r: r["date"], reverse=True)
    rows.sort(key=lambda r: r.get("rank", 1))
    return rows


def public_tags(lang, posts):
    """Public tags in display order (count desc, then name)."""
    counts = {}
    for r in _blog_rows(lang, posts):
        if r.get("private"):
            continue
        for tg in _row_tags(r):
            counts[tg] = counts.get(tg, 0) + 1
    return [tg for tg, _ in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))]


def _tag_alt_pairs(posts):
    """Chinese <-> English tag names, used for tag-page hreflang links."""
    zh2en = {"精读": "Deep reads"}
    en2zh = {"Deep reads": "精读"}

    def add(zs, es):
        if not zs or not es or len(zs) != len(es):
            return
        for z, e in zip(zs, es):
            if z and e:
                zh2en.setdefault(z, e)
                en2zh.setdefault(e, z)

    for p in posts:
        add(p.get("tags") or [], p.get("tags_en") or [])
    for d in DESIGN:
        add(d.get("tags") or [], d.get("tags_en") or [])
    return zh2en, en2zh


def tag_bar(lang, rows, private_rows=None):
    """Every tag on the page, with a count, linked to its own tag page."""
    counts = {}
    for r in rows:
        for tg in _row_tags(r):
            counts[tg] = counts.get(tg, 0) + 1
    ordered = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
    chips = ['<a class="chip" href="%s">%s<span class="count">%d</span></a>'
             % (esc(url(lang, "blog/")), esc("全部" if lang == "zh" else "All"), len(rows))]
    if private_rows:
        label = _private_label(lang)
        hint = "只我可见（私密博客，需要密码）" if lang == "zh" else "Only me (private blog, password required)"
        chips.append('<a class="chip chip--private" href="%s" aria-label="%s" title="%s">%s<span>%s</span></a>'
                     % (esc(url(lang, "blog/private/")), esc(hint), esc(hint), icon("lock"), esc(label)))
    for tg, n in ordered:
        chips.append('<a class="chip" href="%s">%s<span class="count">%d</span></a>'
                     % (esc(_tag_href(lang, tg)), esc(tg), n))
    return '<div class="filters tag-filters" role="group" aria-label="%s">%s</div>' % (
        esc("按标签筛选" if lang == "zh" else "Filter by tag"), "".join(chips))


def search_box(lang):
    placeholder = "搜索标题、摘要或标签…" if lang == "zh" else "Search titles, summaries or tags…"
    return """
    <div class="blog-search">
      <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8"
           stroke-linecap="round" aria-hidden="true"><circle cx="11" cy="11" r="7"/><path d="m20 20-3.6-3.6"/></svg>
      <input id="blog-search" type="search" inputmode="search" autocomplete="off"
             placeholder="{ph}" aria-label="{ph}">
      <button class="blog-search__clear" type="button" id="blog-search-clear" aria-label="{clear}">×</button>
    </div>
    <p class="blog-count small muted" id="blog-count" aria-live="polite"></p>""".format(
        ph=esc(placeholder), clear=esc("清空" if lang == "zh" else "Clear"))


def _blog_item_html(lang, r, filterable=False):
    tags = _row_tags(r)
    note = '<span class="tag tag--mono">%s</span>' % esc(r["badge"]) if r["badge"] else ""
    if filterable:
        tag_html = "".join(
            '<a class="tag tag--link" href="%s">%s</a>'
            % (esc(_tag_href(lang, tg)), esc(tg)) for tg in tags)
    else:
        tag_html = "<span>%s</span>" % esc(r["tags"])
    meta = [note, tag_html]
    if r["minutes"]:
        meta.append("<span>·</span><span>%d %s</span>" % (r["minutes"], esc(ui("min_read", lang))))
    if filterable:
        haystack = " ".join([r["title"], r["summary"]] + tags).lower()
        attrs = ' data-tags="%s" data-search="%s"%s' % (
            esc("|".join(tags)), esc(haystack),
            ' data-private="1"' if r.get("private") else "")
    else:
        attrs = ""
    return """
      <article class="post-item"{attrs}>
        <time datetime="{date}">{date}</time>
        <div>
          <h3><a href="{href}">{title}</a></h3>
          <p>{summary}</p>
          <div class="post-item__meta">{meta}</div>
        </div>
      </article>""".format(
        attrs=attrs,
        date=esc(r["date"]), href=esc(r["href"]), title=esc(r["title"]),
        summary=esc(r["summary"]), meta="".join(meta))


def _private_listing_json(lang, private_rows):
    """Encrypted markup for the dedicated private blog page."""
    label = _private_label(lang)
    heading = "私密博客" if lang == "zh" else "Private blog"
    items = "".join(_blog_item_html(lang, r, filterable=False) for r in private_rows)
    if not items:
        items = '<p class="muted">%s</p>' % esc("暂无私密条目。" if lang == "zh" else "No private entries yet.")
    body = ('<div class="private-page__unlocked-head"><div class="private-gate__eyebrow">%s</div>'
            '<h2>%s</h2></div><div class="post-list">%s</div>') % (esc(label), esc(heading), items)
    return json.dumps(private_blog.encrypt_text(body), ensure_ascii=True, separators=(",", ":"))


def blog_list_html(lang, posts, limit=None, include_design=True, filterable=False):
    all_rows = _blog_rows(lang, posts, include_design=include_design)
    rows = [r for r in all_rows if not r.get("private")]
    private_rows = [r for r in all_rows if r.get("private")] if filterable else []
    if limit:
        rows = rows[:limit]
    if not rows and not private_rows:
        return '<p class="muted">%s</p>' % esc(ui("empty_blog", lang))
    items = [_blog_item_html(lang, r, filterable=filterable) for r in rows]
    html = '<div class="post-list">%s</div>' % "".join(items)
    if filterable:
        empty = ('<p class="muted small" id="blog-empty" hidden>%s</p>'
                 % esc("没有匹配的条目。" if lang == "zh" else "Nothing matches."))
        return tag_bar(lang, rows, private_rows=private_rows) + html + empty
    return html


def person_jsonld(lang):
    return {
        "@context": "https://schema.org",
        "@type": "Person",
        "name": t(PROFILE["name"], lang),
        "alternateName": "Lidong Yu",
        "jobTitle": t(PROFILE["title"], lang),
        "url": L_.SITE_URL,
        "email": "mailto:" + PROFILE["email"],
        "sameAs": [PROFILE["github"], PROFILE["scholar"]],
        "knowsAbout": ["Vision-Language-Action", "World Models", "Autonomous Driving",
                       "Stereo Matching", "Depth Estimation", "Data Closed Loop"],
        "alumniOf": [
            {"@type": "CollegeOrUniversity", "name": t(e["school"], lang)} for e in EDUCATION
        ],
    }


def render_experience(lang):
    rows, toc = [], []
    for i, c in enumerate(CAREER):
        anchor = "exp-%d" % (i + 1)
        toc.append('<a href="#%s">%s</a>' % (anchor, esc(t(c["company_short"], lang))))
        rows.append("""
      <article class="exp-card" id="{anchor}" data-reveal>
        <div class="exp-head">
          <div>
            <h3>{company}</h3>
            <div class="exp-role">{role}</div>
          </div>
          <div class="exp-when">{when}</div>
        </div>
        <div class="exp-scope">{scope}</div>
        <p class="exp-sum">{summary}</p>
        {bullets}
      </article>""".format(
            anchor=anchor,
            when=tag(t(c["when"], lang) if isinstance(c["when"], dict) else c["when"], "tag--mono"),
            company=esc(t(c["company"], lang)),
            role=esc(t(c["role"], lang)),
            scope=esc(t(c["scope"], lang)),
            summary=esc(t(c["summary"], lang)),
            bullets=career_sections_html(lang, c),
        ))

    edu = "".join("""
      <div class="card" data-reveal>
        <div class="card__top">{badge}{when}</div>
        <h3>{school}</h3>
        <p style="margin-top:8px">{degree} · {dept}</p>
        <p class="small muted" style="margin-top:6px">{where}{note}</p>
      </div>""".format(
        badge=tag(e["badge"], "tag--venue"),
        when=tag(e["when"], "tag--mono"),
        school=esc(t(e["school"], lang)),
        degree=esc(t(e["degree"], lang)),
        dept=esc(t(e["dept"], lang)),
        where=esc(t(e["where"], lang)),
        note=(" · " + esc(t(e["note"], lang))) if e["note"] else "",
    ) for e in EDUCATION)

    pats = "".join(
        '<li><span>%s</span><span class="mono small muted">%s</span></li>' % (esc(t(p["title"], lang)), esc(p["no"]))
        for p in PATENTS
    )

    body = """
<section class="section">
  <div class="wrap">
    {head}
    <nav class="exp-toc" aria-label="{toc_label}">{toc}</nav>
    {rows}
  </div>
</section>
<section class="section">
  <div class="wrap wrap--narrow">
    {edu_head}
    <div class="grid grid--2">{edu}</div>
  </div>
</section>
<section class="section">
  <div class="wrap wrap--narrow">
    {pat_head}
    <div class="card">
      <ul style="list-style:none;padding:0;display:grid;gap:12px" class="pat-list">{pats}</ul>
    </div>
    <p class="small muted" style="margin-top:14px">{pat_note}</p>
  </div>
</section>
""".format(
        head=section_head(lang, "职业经历" if lang == "zh" else "Experience", level=1),
        toc_label=esc("跳到某段经历" if lang == "zh" else "Jump to a role"),
        toc="".join(toc),
        rows="".join(rows),
        edu_head=section_head(lang, "教育" if lang == "zh" else "Education", level=2),
        edu=edu,
        pat_head=section_head(lang, "专利" if lang == "zh" else "Patents", level=2),
        pats=pats,
        pat_note=esc("均为中国发明专利，编号为申请号。" if lang == "zh"
                     else "All Chinese invention patents; numbers are application numbers."),
    )
    return page(lang, ("经历 · " if lang == "zh" else "Experience · ") + t(PROFILE["name"], lang),
                "工作经历、教育与专利。" if lang == "zh" else "Work experience, education and patents.",
                "experience.html", body, active="experience")


def render_publications(lang):
    cards = "".join(paper_card(lang, p) for p in PAPERS)
    rows = []
    for i, p in enumerate(PAPERS, 1):
        rows.append(
            "<tr><td>%d</td><td>%s</td><td>%s %s</td><td>%s</td></tr>"
            % (i, esc(p["title"]), esc(p["venue"]), esc(p["year"]),
               '<a href="%s" target="_blank" rel="noopener">paper</a>' % esc(p["paper"])
               + ((' · <a href="%s" target="_blank" rel="noopener">code</a>' % esc(p["code"]))
                  if p.get("code") else "")))

    mcards = []
    for m in MANUSCRIPTS:
        pdfs = "".join(
            link_chip(releases.url_for(fn) or ("/assets/pdf/" + fn.replace(" ", "%20")),
                      label if lang == "zh" else label_en, "doc", external=True)
            for fn, label, label_en in m["pdfs"]
        )
        code = link_chip(m["code"], "Code", "github", external=True) if m["code"] else ""
        mcards.append("""
        <article class="card" data-reveal>
          <div class="card__top">{status}</div>
          <h3>{title}</h3>
          <p style="margin-top:10px">{summary}</p>
          <div class="card__foot"><div class="links">{pdfs}{code}{page_link}</div></div>
        </article>""".format(
            status=tag(m["status"]["zh"] if lang == "zh" else m["status"]["en"], "tag--mono"),
            title=esc(m["title"]),
            summary=t(m["summary"], lang),
            pdfs=pdfs, code=code,
            page_link=link_chip(m["page"], "项目页" if lang == "zh" else "Project page", "link"),
        ))

    body = """
<section class="section">
  <div class="wrap">
    {head}
    <div class="stack-lg">{cards}</div>
  </div>
</section>
<section class="section">
  <div class="wrap wrap--narrow">
    {table_head}
    <div class="card" style="overflow-x:auto">
      <table style="width:100%;border-collapse:collapse;font-size:14px">
        <thead><tr style="text-align:left">
          <th style="padding:8px 10px;border-bottom:1px solid var(--line)">#</th>
          <th style="padding:8px 10px;border-bottom:1px solid var(--line)">{th_title}</th>
          <th style="padding:8px 10px;border-bottom:1px solid var(--line)">{th_venue}</th>
          <th style="padding:8px 10px;border-bottom:1px solid var(--line)">{th_link}</th>
        </tr></thead>
        <tbody>{rows}</tbody>
      </table>
    </div>
  </div>
</section>
<section class="section">
  <div class="wrap wrap--narrow">
    {ms_head}
    <div class="notice notice--warn" style="margin-bottom:20px">
      <div class="notice__title">{ms_notice_title}</div>
      <div>{ms_notice}</div>
    </div>
    <div class="grid grid--2">{mcards}</div>
  </div>
</section>
""".format(
        head=section_head(lang, "论文" if lang == "zh" else "Publications", level=1),
        cards=cards,
        table_head=section_head(lang, "一览表" if lang == "zh" else "At a glance", level=2),
        th_title=esc("标题" if lang == "zh" else "Title"),
        th_venue=esc("会议 / 年份" if lang == "zh" else "Venue / year"),
        th_link=esc("链接" if lang == "zh" else "Links"),
        rows="".join(rows),
        ms_head=section_head(lang, "投稿存档" if lang == "zh" else "Manuscript archive", level=2),
        ms_notice_title=esc("未发表" if lang == "zh" else "Unpublished"),
        ms_notice=esc("以下稿件未见录用记录，因此不列入上方论文列表。"
                      if lang == "zh" else
                      "No acceptance record exists for these drafts, so they are not listed as publications above."),
        mcards="".join(mcards),
    )
    return page(lang, ("论文 · " if lang == "zh" else "Publications · ") + t(PROFILE["name"], lang),
                "发表论文列表，每篇写了问题、方法与结果，并附 arXiv / CVF / AAAI 论文与代码链接。"
                if lang == "zh" else
                "Publication list with the problem, method and results for each paper, plus arXiv / CVF / AAAI "
                "and code links.",
                "publications.html", body, active="publications")


def render_foggy(lang):
    from .data_works import FOGGY
    links = "".join(
        link_chip(href, t(label, lang), icon_name, external=href.startswith("http"))
        for href, label, icon_name in FOGGY["links"]
    )
    body = """
<section class="section section--tight">
  <div class="wrap wrap--narrow">
    <a class="small" href="{projects}">← {back}</a>
  </div>
</section>
<section class="section">
  <div class="wrap wrap--narrow">
    <div class="sec-kicker">{venue}</div>
    <h1 style="font-size:clamp(1.7rem,4vw,2.5rem);letter-spacing:-.03em;max-width:26ch;margin-top:10px">{title}</h1>
    <p class="muted" style="margin-top:12px">{authors}</p>
    <div class="card__tags" style="margin-top:16px">{tags}</div>
    <figure style="margin-top:28px">
      <img src="{figure}" alt="{title}" loading="lazy"
           style="border:1px solid var(--line);border-radius:var(--radius);background:var(--surface-2)">
      <figcaption class="small muted" style="margin-top:10px">{cap}</figcaption>
    </figure>
    <div class="stack-lg" style="margin-top:36px">
      <div><h2 style="font-size:1.15rem">{p_label}</h2><p class="muted" style="margin-top:8px">{problem}</p></div>
      <div><h2 style="font-size:1.15rem">{m_label}</h2><p class="muted" style="margin-top:8px">{method}</p></div>
      <div><h2 style="font-size:1.15rem">{r_label}</h2><p class="muted" style="margin-top:8px">{results}</p></div>
    </div>
    <div class="links" style="margin-top:32px">{links}</div>
  </div>
</section>
""".format(
        projects=url(lang, "projects.html"),
        back=esc("返回项目" if lang == "zh" else "All projects"),
        venue=esc(FOGGY["venue"] + (" · 已发表" if lang == "zh" else " · published")),
        title=esc(FOGGY["title"] if lang == "zh" else FOGGY["title"]),
        authors=esc(FOGGY["authors"]),
        tags="".join(tag(x) for x in FOGGY["tags"]),
        figure=esc(FOGGY["figure"]),
        cap=esc(t(FOGGY["figure_cap"], lang)),
        p_label=esc("问题" if lang == "zh" else "Problem"),
        problem=t(FOGGY["problem"], lang),
        m_label=esc("方法" if lang == "zh" else "Method"),
        method=t(FOGGY["method"], lang),
        r_label=esc("结果" if lang == "zh" else "Results"),
        results=t(FOGGY["results"], lang),
        links=links,
    )
    return page(lang, "%s · %s" % (FOGGY["title"], t(PROFILE["name"], lang)),
                t(FOGGY["problem"], lang)[:150],
                "project9.html", body, active="projects")


def render_projects(lang):
    cards = "".join(project_card(lang, p) for p in PROJECT_PAGES)
    work_blocks = []
    for c in CAREER:
        work_blocks.append("""
        <div class="card" data-reveal>
          <div class="card__top">{when}</div>
          <h3>{company}</h3>
          <div class="tl-role" style="margin-top:6px">{role}</div>
          <p style="margin-top:12px">{summary}</p>
          <ul style="margin-top:12px;padding-left:18px;display:grid;gap:6px">{bullets}</ul>
        </div>""".format(
            when=tag(t(c["when"], lang) if isinstance(c["when"], dict) else c["when"], "tag--mono"),
            company=esc(t(c["company"], lang)),
            role=esc(t(c["role"], lang)),
            summary=t(c["summary"], lang),
            bullets="".join("<li>%s</li>" % t(b, lang) for b in career_flat(c)[:3]),
        ))

    body = """
<section class="section">
  <div class="wrap">
    {head}
    <div class="grid grid--3">{cards}</div>
  </div>
</section>
<section class="section">
  <div class="wrap">
    {deliver_head}
    <div class="grid grid--2">{work}</div>
  </div>
</section>
""".format(
        head=section_head(lang, "项目" if lang == "zh" else "Projects", level=1),
        cards=cards,
        deliver_head=section_head(lang, "量产交付" if lang == "zh" else "Shipped work", level=2),
        work="".join(work_blocks),
    )
    return page(lang, ("项目 · " if lang == "zh" else "Projects · ") + t(PROFILE["name"], lang),
                "8 个项目详解：立体匹配、单目深度、跟踪、模仿学习、视频目标检测，以及背后的量产交付。"
                if lang == "zh" else
                "Eight project deep-dives: stereo matching, monocular depth, tracking, imitation learning and video "
                "object detection, plus the production work behind them.",
                "projects.html", body, active="projects")


def render_opensource(lang):
    counts = {}
    for r in REPOS:
        counts[r["kind"]] = counts.get(r["kind"], 0) + 1
    chips = ['<button class="chip" type="button" data-filter="all" aria-pressed="true">%s<span class="count">%d</span></button>'
             % (esc("全部" if lang == "zh" else "All"), len(REPOS))]
    for g in REPO_GROUPS:
        chips.append('<button class="chip" type="button" data-filter="%s" aria-pressed="false">%s<span class="count">%d</span></button>'
                     % (g["kind"], esc(t(g["label"], lang)), counts.get(g["kind"], 0)))
    chips.append('<button class="chip" type="button" data-filter="finance" aria-pressed="false">%s<span class="count">%d</span></button>'
                 % (esc("金融 · Finance" if lang == "zh" else "Finance"), len(FINANCE["items"])))

    groups = []
    for g in REPO_GROUPS:
        items = [r for r in REPOS if r["kind"] == g["kind"]]
        groups.append("""
      <div data-group style="margin-bottom:36px">
        <div class="sec-head" style="margin-bottom:16px">
          <div class="sec-head__text">
            <h3 style="font-size:1.15rem">{label}</h3>
            <p class="small" style="margin-top:6px">{note}</p>
          </div>
        </div>
        <div class="repo-grid">{cards}</div>
      </div>""".format(
            label=esc(t(g["label"], lang)), note=esc(t(g["note"], lang)),
            cards="".join(repo_card(lang, r) for r in items)))

    fin_items = []
    for it in FINANCE["items"]:
        fin_items.append("""
        <div class="repo" data-kind="finance" data-reveal>
          <div class="repo__name">{icon}<a href="{url}" target="_blank" rel="noopener">{name}</a></div>
          <div class="repo__desc">{desc}</div>
          <div class="repo__meta"><a href="{up}" target="_blank" rel="noopener">upstream ↗</a></div>
        </div>""".format(icon=icon_solid("github"), url=esc(it["url"]), name=esc(it["name"]),
                          desc=esc(t(it["desc"], lang)), up=esc(it["upstream"])))

    body = """
<section class="section">
  <div class="wrap">
    {head}
    <div class="notice" style="margin-bottom:28px">
      <div class="notice__title">{count_title}</div>
      <div>{count_body}</div>
    </div>
    <div class="filters">{chips}</div>
    {groups}
    <div data-group style="margin-bottom:36px">
      <div class="sec-head" style="margin-bottom:16px">
        <div class="sec-head__text">
          <h3 style="font-size:1.15rem">{fin_title}</h3>
          <p class="small" style="margin-top:6px">{fin_lead}</p>
        </div>
      </div>
      <div class="repo-grid">{fin_items}</div>
      <p class="small muted" style="margin-top:14px">{fin_note}</p>
    </div>
    <div class="notice notice--warn">
      <div class="notice__title">{fork_title}</div>
      <div>{fork_body} <a href="{github}" target="_blank" rel="noopener">github.com/{handle}</a></div>
    </div>
  </div>
</section>
""".format(
        head=section_head(lang, "开源" if lang == "zh" else "Open source", level=1),
        count_title=esc("口径说明" if lang == "zh" else "How this is counted"),
        count_body=esc("GitHub 上我有 134 个公开仓库，其中只有 39 个是我自己创建的，另外 95 个是 fork。"
                       "这里只展示我自己写的 39 个，按类型分类；fork 不列为作品。"
                       if lang == "zh" else
                       "I have 134 public repos; only 39 were created by me and 95 are forks. Only my own 39 appear "
                       "here, grouped by type — forks are not presented as work."),
        chips="".join(chips),
        groups="".join(groups),
        fin_title=esc(t(FINANCE["title"], lang)),
        fin_lead=esc(t(FINANCE["lead"], lang)),
        fin_items="".join(fin_items),
        fin_note=esc(t(FINANCE["note"], lang) if False else ""),
        fork_title=esc(t(FORKS["title"], lang)),
        fork_body=esc(t(FORKS["body"], lang)),
        github=esc(PROFILE["github"]), handle=esc(PROFILE["handle"]),
    )
    return page(lang, ("开源 · " if lang == "zh" else "Open source · ") + t(PROFILE["name"], lang),
                "39 个自建 GitHub 仓库，按研究、工具、知识媒体、归档与金融方向分类。"
                if lang == "zh" else
                "39 GitHub repos I created, grouped into research, tools, knowledge/media, archive and finance.",
                "opensource.html", body, active="opensource")


def render_tag_index(lang, posts, tg):
    """Standalone page for one tag, linked from the blog's tag chips."""
    rows = _tag_rows(lang, posts, tg)
    items = [_blog_item_html(lang, r, filterable=True) for r in rows]
    if items:
        listing = '<div class="post-list">%s</div>' % "".join(items)
    else:
        listing = '<p class="muted">%s</p>' % esc(ui("empty_blog", lang))
    if lang == "zh":
        if tg == "精读":
            desc_text = "论文与方法精读合集，共 %d 篇。" % len(rows)
        else:
            desc_text = "标签「%s」下的页面，共 %d 篇。" % (tg, len(rows))
        back_text = "← 返回博客，查看全部标签"
        eyebrow = "标签页"
    else:
        if tg == "Deep reads":
            desc_text = "Paper and method deep reads, %d pages." % len(rows)
        else:
            desc_text = "Pages tagged “%s”: %d." % (tg, len(rows))
        back_text = "← Back to the blog and all tags"
        eyebrow = "Tag"
    body = """
<section class="section">
  <div class="wrap wrap--narrow">
    <p class="muted small">{eyebrow}</p>
    {head}
    <p class="muted">{desc}</p>
    {search}
    {listing}
    <p class="muted small" id="blog-empty" hidden>{empty}</p>
    <p class="muted" style="margin-top:22px"><a href="{back}">{back_text}</a></p>
  </div>
</section>
""".format(
        eyebrow=esc(eyebrow), head=section_head(lang, tg, level=1), desc=esc(desc_text),
        search=search_box(lang), listing=listing,
        empty=esc("没有匹配的条目。" if lang == "zh" else "Nothing matches."),
        back=esc(url(lang, "blog/")), back_text=esc(back_text))
    zh2en, en2zh = _tag_alt_pairs(posts)
    alt = (zh2en if lang == "zh" else en2zh).get(tg)
    if alt:
        zh_tg = tg if lang == "zh" else alt
        en_tg = alt if lang == "zh" else tg
        zh_path = "blog/tag/%s/" % quote(zh_tg, safe="")
        en_path = "blog/tag/%s/" % quote(en_tg, safe="")
        alternatives = [
            ("zh-CN", abs_url("zh", zh_path)),
            ("en", abs_url("en", en_path)),
            ("x-default", abs_url("zh", zh_path)),
        ]
        alt_path = en_path if lang == "zh" else zh_path
    else:
        alternatives = []
        alt_path = "blog/"
    return page(lang, "%s · %s" % (tg, ui("blog_title", lang)),
                "标签页：%s" % tg if lang == "zh" else "Tag page: %s" % tg,
                "blog/tag/%s/" % quote(tg, safe=""), body, active="blog",
                alt_path=alt_path, alternatives=alternatives)


def render_blog_index(lang, posts):
    note = ""
    if lang != "zh":
        note = ('<p class="muted small" style="margin-bottom:24px">'
                'The three posts below are written in English. The research sites are written in Chinese; '
                'each one opens with a short English summary.</p>')
    deep_tag = "精读" if lang == "zh" else "Deep reads"
    deep_count = len(_tag_rows(lang, posts, deep_tag))
    if deep_count:
        if lang == "zh":
            feature = ('<div class="notice" style="margin-bottom:20px">'
                       '<div class="notice__title">精读</div><div>论文与方法精读合集已整理成独立标签页：'
                       '<a href="%s">精读页（%d 篇）</a>。</div></div>') % (
                           esc(_tag_href(lang, deep_tag)), deep_count)
        else:
            feature = ('<div class="notice" style="margin-bottom:20px">'
                       '<div class="notice__title">Deep reads</div><div>Paper and method deep reads now have a '
                       'standalone tag page: <a href="%s">Deep reads (%d pages)</a>.</div></div>') % (
                           esc(_tag_href(lang, deep_tag)), deep_count)
    else:
        feature = ""
    body = """
<section class="section">
  <div class="wrap wrap--narrow">
    {head}
    {note}
    {feature}
    {search}
    {list}
    <div class="notice" style="margin-top:20px">
      <div class="notice__title">RSS</div>
      <div>{rss_note} <a href="{feed}">{feed}</a></div>
    </div>
  </div>
</section>
""".format(
        head=section_head(lang, "博客" if lang == "zh" else "Blog", level=1),
        note=note,
        feature=feature,
        search=search_box(lang),
        list=blog_list_html(lang, posts, filterable=True),
        rss_note=esc("订阅：" if lang == "zh" else "Subscribe: "),
        feed=("/blog/feed.xml" if lang == "zh" else "/en/blog/feed.xml"),
    )
    return page(lang, (ui("blog_title", lang) + " · " + t(PROFILE["name"], lang)),
                t_ui_desc(lang), "blog/index.html", body, active="blog")


def render_private_blog(lang, posts):
    private_rows = [r for r in _blog_rows(lang, posts) if r.get("private")]
    payload = _private_listing_json(lang, private_rows)
    label = _private_label(lang)
    back_href = url(lang, "blog/")
    if lang == "zh":
        heading = "私密博客"
        desc = "输入密码后查看「只我可见」下的条目。"
        pw_label, unlock_text, wrong = "密码", "解锁", "密码不对，请再试一次。"
        back_text = "← 返回博客"
    else:
        heading = "Private blog"
        desc = "Enter the password to view the entries under “Only me”."
        pw_label, unlock_text, wrong = "Password", "Unlock", "That password is not right. Please try again."
        back_text = "← Back to blog"
    body = """
<section class="section">
  <div class="wrap wrap--narrow">
    <div class="private-page" id="private-blog">
      <div class="private-gate__card private-page__card">
        <div id="private-blog-gate">
          <div class="private-gate__eyebrow">{label}</div>
          <h1>{heading}</h1>
          <p class="private-gate__desc">{desc}</p>
          <form id="private-blog-form" autocomplete="off">
            <label class="private-gate__label" for="private-blog-input">{pw_label}</label>
            <input class="private-gate__input" id="private-blog-input" name="password" type="password" autocomplete="off" autocapitalize="off" spellcheck="false" required>
            <p class="private-gate__error" id="private-blog-error" role="alert" hidden data-wrong="{wrong}">{wrong}</p>
            <div class="private-gate__actions">
              <button type="submit" class="btn btn--primary">{unlock_text}</button>
            </div>
          </form>
        </div>
        <div id="private-blog-list" hidden></div>
        <p class="private-page__back"><a href="{back_href}">{back_text}</a></p>
      </div>
      <script type="application/json" id="private-posts-payload">{payload}</script>
    </div>
  </div>
</section>
""".format(
        label=esc(label), heading=esc(heading), desc=esc(desc), pw_label=esc(pw_label),
        wrong=esc(wrong), unlock_text=esc(unlock_text), back_href=esc(back_href),
        back_text=esc(back_text), payload=payload.replace("</", "<\\/"))
    return page(lang, label + " · " + t(PROFILE["name"], lang), desc,
                "blog/private/index.html", body, active="blog", noindex=True)


def t_ui_desc(lang):
    return t({"zh": "关于 VLA、世界模型、数据闭环与感知工程落地的研究笔记。",
              "en": "Research notes on VLA, world models, data loops and perception engineering."}, lang)


def _toc_items(html_body):
    """Extract (level, id, text) for h2/h3 headings of a rendered post."""
    items = []
    for m in re.finditer(r'<h([23]) id="([^"]+)">(.*?)</h\1>', html_body):
        label = html.unescape(re.sub(r"<[^>]+>", "", m.group(3))).strip()
        items.append((int(m.group(1)), m.group(2), label))
    return items


def _toc_html(items):
    out = ['<nav class="toc" aria-label="本页目录">',
           '<div class="toc-title">本页目录 <span>TOC</span></div>',
           '<ol class="toc-list">']
    for level, hid, label in items:
        out.append('<li class="toc-h%d"><a href="#%s">%s</a></li>' % (level, html.escape(hid), esc(label)))
    out += ['</ol>', '</nav>']
    return "".join(out)


def _post_layout(html_body, with_toc):
    """Wrap tables for horizontal scrolling; optionally add a sticky TOC."""
    body = html_body.replace("<table>", '<div class="table-wrap"><table>')
    body = body.replace("</table>", "</table></div>")
    if not with_toc:
        return '<div class="wrap wrap--narrow"><div class="prose">%s</div></div>' % body
    toc = _toc_html(_toc_items(body))
    return (
        '<div class="wrap post-layout">'
        '  <div class="post-main">'
        '    <details class="toc-mobile"><summary>本页目录 · 点击展开</summary>%s</details>'
        '    <div class="prose">%s</div>'
        '  </div>'
        '  <aside class="toc-side" aria-label="本页目录">%s</aside>'
        '</div>' % (toc, body, toc)
    )


def render_post(lang, post, posts):
    title = post["title"] if lang == "zh" else post["title_en"]
    summary = post["summary"] if lang == "zh" else post["summary_en"]
    tags = "".join(tag(x) for x in (post["tags"] if lang == "zh" else (post.get("tags_en") or post["tags"])))
    others = [p for p in posts if p["slug"] != post["slug"]][:2]
    html_body = post["html"] if lang == "zh" else (post.get("html_en") or post["html"])
    minutes = post["minutes"] if lang == "zh" else (post.get("minutes_en") or post["minutes"])
    # a post without an English body is shown in Chinese, with a note
    note = ""
    if lang != "zh" and not post.get("html_en"):
        note = '<div class="notice" style="margin-bottom:20px"><div>本文暂只有中文版本 · this note is in Chinese only.</div></div>'
    more = ""
    if others:
        more = """
<section class="section section--tight">
  <div class="wrap wrap--narrow">
    <h2 style="font-size:1.1rem;margin-bottom:12px">%s</h2>
    %s
  </div>
</section>""" % (esc("继续读" if lang == "zh" else "Keep reading"), blog_list_html(lang, others, include_design=False))

    with_toc = str(post.get("toc", "")).strip().lower() in ("1", "true", "yes", "on")
    content = _post_layout(html_body, with_toc)
    body = """
<article>
  <header class="post-header wrap wrap--narrow">
    <a class="small" href="{blog}">← {back}</a>
    <h1 style="margin-top:14px">{title}</h1>
    <div class="post-meta">
      <time datetime="{date}">{date}</time><span class="sep"></span>
      <span>{minutes} {min_label}</span><span class="sep"></span>
      <span>{tags}</span>
    </div>
  </header>
  {content}
</article>
{more}
""".format(
        blog=url(lang, "blog/index.html"), back=esc(ui("back_blog", lang)),
        title=esc(title), date=esc(post["date"]), minutes=minutes,
        min_label=esc(ui("min_read", lang)), tags=tags,
        note=note, content=content, more=more,
    )
    jsonld = {
        "@context": "https://schema.org",
        "@type": "BlogPosting",
        "headline": title,
        "datePublished": post["date"],
        "inLanguage": "zh-CN" if lang == "zh" else "en",
        "author": {"@type": "Person", "name": "Lidong Yu"},
        "description": summary,
        "mainEntityOfPage": L_.abs_url(lang, "blog/%s.html" % post["slug"]),
    }
    # same language-relative path in both directions; url() adds the prefix
    alt = ("blog/%s.html" % post["slug"]) if post.get("html_en") else "blog/index.html"
    return page(lang, title + " · " + t(PROFILE["name"], lang), summary,
                "blog/%s.html" % post["slug"], body, active="blog",
                jsonld=jsonld, show_progress=True, alt_path=alt)


def render_about(lang):
    resume_rows = [
        ("EN", "/resume/Lidong-Yu-Resume-EN.pdf", "2 页 · 英文" if lang == "zh" else "2 pages · English"),
        ("中文", "/resume/Lidong-Yu-Resume-CN.pdf", "2 页 · 中文" if lang == "zh" else "2 pages · Chinese"),
        ("EN+", "/resume/Lidong-Yu-Resume-Detailed-EN.pdf",
         "3 页 · 英文详细版" if lang == "zh" else "3 pages · detailed English"),
        ("中文+", "/resume/Lidong-Yu-Resume-Detailed-CN.pdf",
         "3 页 · 中文详细版" if lang == "zh" else "3 pages · detailed Chinese"),
    ]
    rbuttons = "".join(
        '<a class="link-chip" href="%s" target="_blank" rel="noopener">%s<span>%s</span></a>'
        % (esc(href), icon("download"), esc(label + " · " + meta))
        for label, href, meta in resume_rows
    )

    body = """
<section class="section">
  <div class="wrap wrap--narrow">
    {head}
    <div class="grid grid--2" style="align-items:start;gap:28px">
      <div class="prose" style="font-size:16px">
        <p>{p1}</p>
        <p>{p2}</p>
        <p>{p3}</p>
      </div>
      <div class="card">
        <h3>{contact_title}</h3>
        <div class="stack-sm" style="margin-top:14px">
          <div><span class="small muted">{lbl_email}</span><br><a href="mailto:{email}">{email}</a></div>
          <div><span class="small muted">{lbl_phone}</span><br><span class="mono">{phone}</span></div>
          <div><span class="small muted">{lbl_loc}</span><br>{loc}</div>
          <div><span class="small muted">{lbl_web}</span><br>
            <a href="{github}" target="_blank" rel="noopener">GitHub</a> ·
            <a href="{scholar}" target="_blank" rel="noopener">Scholar</a>
          </div>
        </div>
        <div class="btn-row-inline" style="margin-top:20px">
          <button class="btn btn--sm" type="button" data-copy="{email}">{copy_icon}<span>{copy_label}</span></button>
        </div>
      </div>
    </div>
    <div class="card" style="margin-top:24px">
      <h3>{resume_title}</h3>
      <p class="small muted" style="margin-top:6px">{resume_desc}</p>
      <div class="links" style="margin-top:16px">{rbuttons}</div>
    </div>
  </div>
</section>
<section class="section">
  <div class="wrap wrap--narrow">
    {timeline_head}
    {timeline}
  </div>
</section>
""".format(
        head=section_head(lang, "关于" if lang == "zh" else "About", level=1),
        p1=esc("我是于立冬。2016–2019 年在北京理工大学读计算机视觉硕士，导师是贾云得教授和武玉伟教授，"
               "做立体匹配与单目深度估计。2019 年起做自动驾驶算法，先后在驭势科技南京 AI 研究院、蔚来、"
               "元戎启行、地平线、NVIDIA 和新石器慧通工作，做过感知、跟踪、数据闭环与端到端。"
               if lang == "zh" else
               "I am Lidong Yu. I did my master's in computer vision at Beijing Institute of Technology "
               "(2016–2019) with Prof. Yunde Jia and Prof. Yuwei Wu, working on stereo matching and monocular depth. "
               "From 2019 I worked on autonomous-driving algorithms at UISEE's Nanjing AI Research Institute, NIO, "
               "DeepRoute.ai, Horizon Robotics, NVIDIA and Neolix, across perception, tracking, data loops and "
               "end-to-end driving."),
        p2=esc("目前关注 VLA（视觉-语言-动作模型）与世界模型"
               "（World Action Model）的落地，以及端到端自动驾驶的评测与数据闭环。"
               if lang == "zh" else
               "Current interest: landing VLA (vision-language-action) models and world models, and evaluation "
               "and data loops for end-to-end autonomous driving."),
        p3=esc("开放全职与顾问机会。" if lang == "zh" else "Open to full-time and advisory roles."),
        contact_title=esc("联系方式" if lang == "zh" else "Contact"),
        lbl_email=esc("邮箱" if lang == "zh" else "Email"),
        lbl_phone=esc("电话" if lang == "zh" else "Phone"),
        lbl_loc=esc("坐标" if lang == "zh" else "Based in"),
        lbl_web=esc("在线" if lang == "zh" else "Elsewhere"),
        email=esc(PROFILE["email"]), phone=esc(PROFILE["phone"]),
        loc=esc(t(PROFILE["location"], lang)),
        github=esc(PROFILE["github"]), scholar=esc(PROFILE["scholar"]),
        copy_icon=icon("copy"), copy_label=esc(ui("copy_email", lang)),
        resume_title=esc("简历下载" if lang == "zh" else "Resume downloads"),
        resume_desc=esc("四个版本：简版 / 详细版 × 中英文。"
                        if lang == "zh" else "Four versions: short / detailed × Chinese / English."),
        rbuttons=rbuttons,
        timeline_head=section_head(lang, "经历速览" if lang == "zh" else "Career at a glance", level=2),
        timeline=career_timeline(lang, limit=6, show_bullets=False),
    )
    return page(lang, ("关于 · " if lang == "zh" else "About · ") + t(PROFILE["name"], lang),
                "于立冬（Lidong Yu）：自动驾驶算法，关注 VLA 与世界模型的落地。简历下载、联系方式与经历速览。"
                if lang == "zh" else
                "Lidong Yu: autonomous-driving algorithms, working on landing VLA and world models. Resume "
                "downloads, contact details and a career overview.",
                "about.html", body, active="about")


def render_404(lang="zh"):
    body = """
<section class="section" style="min-height:52vh;display:grid;place-items:center">
  <div class="wrap wrap--narrow" style="text-align:center">
    <div class="sec-kicker">404</div>
    <h1 style="font-size:clamp(2rem,6vw,3.2rem);margin-top:10px">%s</h1>
    <p class="muted" style="margin-top:14px;max-width:46ch;margin-inline:auto">%s</p>
    <div class="cta-row" style="justify-content:center">%s%s</div>
  </div>
</section>""" % (
        esc("这个页面不在了" if lang == "zh" else "This page is gone"),
        esc("链接可能已经更新。可以从主页重新开始，或者直接找我要东西。"
            if lang == "zh" else
            "The link may have moved. Start again from the home page, or just ask me for what you need."),
        btn("/", "回到主页" if lang == "zh" else "Home", "btn btn--primary", "arrow"),
        btn("mailto:" + PROFILE["email"], PROFILE["email"], "btn", "mail"),
    )
    return page(lang, "404 · " + t(PROFILE["name"], lang),
                "页面不存在" if lang == "zh" else "Page not found",
                "404.html", body, active="", noindex=True)
