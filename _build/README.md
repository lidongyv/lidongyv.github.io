# lidongyv.github.io

于立冬 / Lidong Yu 的个人主页与博客 —— **纯静态站点**，面向 VLA（Vision-Language-Action）与世界模型（World Action Model）落地方向的求职展示。

线上地址：<https://lidongyv.github.io/>

---

## 这是什么技术栈

**没有技术栈。** 输出的是预渲染好的 HTML + 一个手写 CSS + 一个小 JS，GitHub Pages 直接托管：

- 不依赖 Jekyll（仓库根目录有 `.nojekyll`），不消耗「每小时 10 次构建」配额；
- 发布由 `.github/workflows/pages.yml` 完成：仓库的 Pages 配置是 `build_type: workflow`，
  没有 workflow 就不会发布（2022-10-29 之后站点停止更新就是这个原因，现已修好）；
- 无外部字体、无 CDN、无追踪脚本，首屏没有任何阻塞资源；
- 深色模式自动跟随系统，也可手动切换并记忆；
- 中英双语，右上角切换。

## 目录结构

```
.                          ← GitHub Pages 从这里发布
├─ index.html              首页（中文）
├─ experience.html         工作经历
├─ publications.html       论文（8 篇详解 + 未发表手稿存档）
├─ projects.html           项目（8 个项目页入口 + 量产交付）
├─ opensource.html         开源（39 个自建仓库，按类型分类）
├─ about.html              关于 / 联系方式 / 简历下载
├─ blog/                   博客：index.html、每篇一个 HTML、feed.xml
├─ design/                 研究站：7 个独立成站的研究笔记与综述（见下文）
├─ en/                     以上全部页面的英文版
├─ 404.html
├─ sitemap.xml  robots.txt
├─ project1.html … project8.html   ← 旧版项目页（保持原 URL，见下文）
├─ resume/                 4 份简历 PDF
├─ assets/
│  ├─ site/                新站样式、脚本、favicon
│  ├─ og/                  社交分享图（1200×630）
│  ├─ img/  pdf/ css/ js/  fonts/   ← 旧站素材，仍在被使用
└─ _build/                 ★ 站点生成器与全部内容源
```

**要改内容，只改 `_build/`，不要手改生成出来的 HTML**——下次构建会覆盖。

## 构建 / 预览 / 部署

**一条命令发布**（推荐，日常只用这个）：

```powershell
publish.cmd                       # 或 python _build\publish.py -m "说明"
```

它依次做：从源目录重建所有子站 → 结构自检 → 有变化才提交 → 推送（git 重试失败自动走 GitHub API）→ 等**本次提交**的 Pages 部署跑完 → 抓几个 URL 打印状态码。约 3–5 分钟。

分步执行（调试时用）：

```powershell
python _build\build.py            # 生成站点（Python 3.9+，只用标准库）
python _build\check.py            # 标签闭合 / 内部链接 / 资源存在 / 模板残留
python _build\preview.py 8000     # 本地预览 http://127.0.0.1:8000/
python _build\publish.py --dry-run  # 只重建并列出将提交的改动
```

推送后 `.github/workflows/pages.yml` 自动发布，约 1 分钟；Pages 的 HTML 缓存是 `max-age=600`，急看按 Ctrl+F5。

## 内容在哪里改

| 想改什么 | 改哪个文件 |
|---|---|
| 姓名、邮箱、电话、一句话定位、求职状态、方向关键词 | `_build/gen/data_core.py` → `PROFILE` / `FOCUS_AREAS` |
| 工作经历（按 detailed 简历原样，**不要删条目**） | `_build/gen/data_career.py` → `CAREER` |
| 教育 | `_build/gen/data_core.py` → `EDUCATION` |
| 论文（标题、作者、链接、问题/方法/结果） | `_build/gen/data_works.py` → `PAPERS` |
| 未发表手稿存档 | `_build/gen/data_works.py` → `MANUSCRIPTS` |
| 专利 | `_build/gen/data_works.py` → `PATENTS` |
| 项目卡片 | `_build/gen/data_works.py` → `PROJECT_PAGES` |
| GitHub 仓库与分类 | `_build/gen/data_repos.py` → `REPOS` / `REPO_GROUPS` |
| 金融/量化板块 | `_build/gen/data_repos.py` → `FINANCE` |
| **博客里的项目 / 报告 / 阅读站** | `_build/gen/data_design.py` → `DESIGN` |
| 长文 | `_build/posts/<slug>.md`（英文版 `<slug>.en.md`） |
| 导航栏、页脚、UI 文案 | `_build/gen/layout.py` → `NAV` / `UI` |
| 配色、排版、间距 | `_build/assets/site.css`（变量集中在文件开头） |
| 本机源目录 / 脱敏词 / 密码 | `_build/sources.local.json`（**gitignore，不进仓库**） |

## 新增内容：`projects/` 约定

**2026-11-24 起，新工程直接放进仓库自己的 `projects/<slug>/`**，不再依赖仓库外的目录。

```
projects/<slug>/          原始工程（进 git，随便改，历史可追溯）
      ↓  publish.cmd
blog/<slug>/              生成物：注入顶部导航、脱敏、图片转 WebP
```

在 `_build/gen/data_design.py` 的 `DESIGN` 里加一条即可：

```python
{"slug": "my-project", "root": "repo", "src": "my-project", "images": "webp",
 "title": "中文标题", "title_en": "English title",
 "summary": "一两句摘要。", "summary_en": "One or two sentences.",
 "tags": ["具身"], "tags_en": ["Embodied"]},
```

- `root: "repo"` → 读 `<repo>/projects/`；`root: "design"` / `"demos"` → 读仓库外的旧目录（历史项目保持不动）。
- 入口页：源目录有 `index.html` 自动用；否则用 `"index": "sub/entry.html"`，构建会拷成根 `index.html` 并加 `<base>` 保住相对链接。
- 双语站（页面自带中/EN 切换）加 `"bilingual": True`；带密码层的加 `"unlock": True`。
- 单文件上限 6 MB；PDF / zip / 视频不进站点（放 Release）。别人的论文全文不要挂，改成链接。

**`blog/` 下的一切都是生成物，手改会在下次构建被覆盖。**

### 新增一篇博客

在 `_build/posts/` 新建 `<slug>.md`，开头写 front matter：

```markdown
---
title: 中文标题
title_en: English title
date: "2026-12-28"        # 首次可不写；更新旧文必须显式改为本次发布日期
tags: VLA, 世界模型
summary: 一句话中文摘要。
summary_en: One-line English summary.
---

正文用 Markdown（支持标题、列表、表格、代码块、引用、链接、图片）。
```

英文版另存 `<slug>.en.md`（纯正文，无需 front matter），会发布到 `/en/blog/<slug>.html`，语言切换直达对译版。
然后 `publish.cmd`，会自动出现在列表、搜索、标签、RSS 和 sitemap 里。

**日期**：front matter 有 `date` 时以它为准；没有时取 `min(ctime, mtime)`（最早存在时间），所以**更新旧文不会自动刷新索引日期**。改旧文时务必把 `date` 改成本次发布日期，并核对 `/blog/` 对应卡片的 `<time datetime>`。

### 标签页与精读页

- 每个公开 tag 自动生成独立页：`/blog/tag/<tag>/`、`/en/blog/tag/<tag>/`。首页 tag chip 与卡片上的 tag 直接链接到标签页，不再用 `?tag=` 前端筛选。
- 长文的 tag 写在 front matter 的 `tags` / `tags_en`；项目/阅读站的 tag 写在 `_build/gen/data_design.py` 的 `tags` / `tags_en`。生成逻辑在 `render.py` 的 `public_tags` / `render_tag_index`，`build.py` 调用。
- 论文/方法精读页在具体 tag 外再加 `精读`（英文 `Deep reads`）；博客首页顶部有「精读」notice 直达 `/blog/tag/精读/`。
- **方法 Wiki 的子页单独上列表**：`render.py::_method_wiki_rows` 自动扫描 `projects/method-wiki/*.html`（除 `index.html`），把每个子页作为独立博客条目加入主列表、搜索和标签页；标题取 `<h1>`、摘要取 `<p class="sub">`、日期取文件最早存在时间，统一标签 `RL / 精读 / 方法精读`（英文 `RL / Deep reads / Methods`）。所以 `wevo.html` 等会直接出现在 `/blog/tag/RL/` 与 `/blog/tag/精读/`；新增方法页不需要手工加 `DESIGN`。
- **其他 survey 的子页自动扫描**：`render.py::SURVEY_CHILDREN` 覆盖 `wam-survey/papers`（20）、`world-model-reading/papers`（51，排除 index）、`cvpr-awards/papers`（104）、`cosmos-reading/papers`（10）、`gs-reading/pages`（10）、`vla-rl` 根下文档（4），同样作为独立条目进入主列表与标签页。
- **标签页排序**：`_tag_rows` 先按 `rank`（0=survey/阅读站入口，1=普通文章，2=精读子页）再按日期倒序；所以 survey 总在子页之前。
- `check.py` 会把 `blog/tag/*/index.html` 与 `en/blog/tag/*/index.html` 纳入检查；**不要手改 `blog/tag/` 下的生成物**。

### 新增一篇论文

在 `_build/gen/data_works.py` 的 `PAPERS` 列表最前面加一条（字段照抄相邻条目）。
`badges` 可选值：`oral`、`spotlight`、`first`（第一作者）、`preprint`、`technical report`。
`authors` 里用 `("Lidong Yu", 1)` 标记自己，`1` 会渲染成高亮下划线。

## 关于「诚实标注」

`/publications.html` 分两块：

1. **8 篇同行评审论文** —— 每条都有 arXiv / CVF / AAAI 官方链接，全部核验过。
2. **未发表手稿与投稿存档** —— `project2/3/4` 上的那几份稿子。经核验它们是**匿名评审稿**，
   查不到录用记录、没有 DOI、OpenAlex 与 Crossref 均无条目。
   因此明确标为未发表，**不混进论文列表**。求职场景下这一点很重要。

如果你后来真的中了一篇，把它从 `MANUSCRIPTS` 移到 `PAPERS` 即可。

## 旧版项目页为什么还在

`project1.html … project8.html` 是旧版 Jekyll 的产物。**四份简历 PDF 都直接链到这几个 URL**，所以它们必须继续可用。

- 内容**原样保留**（`_build/legacy.py` 从 `_layouts/project*.html` 读取后转成独立静态页）；
- 继续加载旧的 `assets/css/main.css`，视觉不变；
- 顶部加了一条「← 返回新主页 / Home」的细栏；
- 顺手修了 3 个旧站遗留的死链（详见 `_build/docs/migration.md`）。

## 研究站：已并入博客（/blog/）

原来单独挂在 `/design/` 的研究站，现在和文章合并成一个博客列表：每条要么是
`/blog/<slug>.html`（Markdown 文章），要么是 `/blog/<slug>/`（一个站点）。没有独立的
「研究站」入口了。

由 `_build/design.py` 从两个源目录复制，清单在 `_build/gen/data_design.py`。
**源目录与密码写在 `_build/sources.local.json`（已 gitignore），不进仓库。**

| 源 | 说明 | 条目 |
|---|---|---|
| `design` | 个人研究站点 | 7 个（世界模型综述、3DGS 阅读站、精读笔记、具身 WAM、蒸馏、FSD、VLA-RL） |
| `demos` | 论文阅读与方案文档 | 20 个站点 + `world-model` 内部的 13 个子页面各成一条 |

`demos` 组标了 `"images": "webp"`：截图重新编码（最长边 1500、q80），HTML 引用同步改成 `.webp`。

### 密码页

`world-model` 的入口页把正文用 AES-256-GCM 加密在 `<script id="wm-payload">` 里，**密码校验脚本
同时是渲染器**，直接删掉会让页面空白。所以构建时会真正解密（`_build/tools/decrypt_wm.mjs`，
Node WebCrypto，密码取自本地配置），把明文注入 `<main>`，再移除密码层与校验脚本。当前发布页已无密码。

日期不手写：取该条目源文件的**最早存在时间**（每个文件取 ctime 与 mtime 中更早者，再取整组最早）。

**只发布自建正文**，以下内容被排除：

| 排除项 | 原因 |
|---|---|
| `*.pdf` | 论文 PDF（两个源合计 1.7 GB），既超出 Pages 容量，也不是我们该托管的 |
| `raw/` | 抓取的 CVPR / ICCV 会议页面 |
| 保存的 arXiv 论文页 | 第三方全文，且依赖 arxiv 自己的 `/static/` 资源 |
| 公众号文章副本 | 别人写的，不是你的博客 |
| `__pycache__`、`*.pyc`、`*.bin`、`*.whl`、`*.tex`、`*.mp4`、会话转储 | 构建垃圾 |
| 单文件 > 6 MB | 体积保护 |
| 与公司相关的 demo | 见下 |

### 脱敏

`demos` 里 56 个目录多数是公司项目（运营数据、OKR、issue 管理、团队信息、量产方案等），
**只挑出与公司完全无关的 5 个论文阅读项目**。构建时还会做一次文本脱敏：

- 替换表在 `sources.local.json` 的 `scrub` 里（同样是 gitignore 的），代码里不出现公司名；
- 每次构建会打印替换次数，当前为 **0**（这 5 个项目本身不含公司标识）；
- 发布前可用这条命令复核：搜索 `design/` 下所有 html/md/json/txt，应当 0 命中。

如果源目录新增了项目：在 `_build/gen/data_design.py` 里加一条（slug / root / src / 标题 /
摘要 / 标签），然后 `python _build/build.py`。构建会先清空 `design/` 再复制，删掉条目对应站点即消失。

## 容量与成本

- 发布内容约 **135 MB**（`design/` 113.8 MB + 其余 20.8 MB），GitHub Pages 上限 **1 GB**（约 13%）；
- 12 个论文 / 报告 PDF（共 133 MB）已迁到 Release
  [`papers-2026-11`](https://github.com/lidongyv/lidongyv.github.io/releases/tag/papers-2026-11)，
  页面链接直接指向 Release 下载地址，不再占用 Pages 配额，也不会再吃站点流量；
- 166 张旧项目截图已转成 WebP（53.4 MB → 12.3 MB）。原图由 tag `images-png-originals` 固定，
  恢复命令：`git checkout images-png-originals -- assets/img`；
- 仓库已改为 public，所以 **GitHub Pages 用 Free 就够了**，Pro 年费可以停掉；
- 详细测算见 [`_build/docs/github-pages-capacity.md`](_build/docs/github-pages-capacity.md)。

> 注意：**如果以后把仓库改回 private**，私有仓库的 Release 资产不能公网下载，这些链接会全部 404。
> 届时把 `_build/gen/releases.py` 的 `ENABLED` 改回 `False`，从 git 历史恢复 `assets/pdf/`，重新构建推送。

## 备份与回滚

改动前做了三份快照（`_backup/`，已 gitignore，不会推送）：

| 快照 | 内容 |
|---|---|
| `_backup\git-history-*.bundle` | 完整 git 历史（所有分支 + tag） |
| `_backup\worktree-*.zip` | 改动前的完整工作树 |
| `git tag pre-redesign-*` | 仓库内轻量快照，`git checkout` 即回滚 |

## 文档索引

| 文档 | 内容 |
|---|---|
| `_build/docs/migration.md` | 本次重构做了什么、URL 对照表、保留清单、回滚方式 |
| `_build/docs/github-pages-capacity.md` | GitHub Pages 容量/流量/付费的完整调研与实测 |
| `_build/docs/research/papers.md` | 8 篇论文 + 4 份手稿的逐条核验记录（含链接、页码、判定依据） |
| `_build/docs/research/github-own-repos.md` | 134 个公开仓库的盘点：39 个自建 + 95 个 fork，分类依据 |

## 许可

站点内容（文字、简历、图片）版权归于立冬，未经许可请勿转载。
`_build/` 下的生成器代码可自由参考。
