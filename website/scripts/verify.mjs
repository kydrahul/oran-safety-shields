// Post-build verification for the simplified static research site.
// Architecture: one landing page (overview) + one detail page (Method & Evidence).
// Run automatically by `npm run build`; can also be run on its own with `npm run verify`.
// Node >= 22.23.4 (uses only built-in modules).
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const dist = path.join(root, 'dist');

// Same base-path and site logic as astro.config.mjs.
const rawBase = process.env.BASE_PATH ?? '/oran-safety-shields';
const base = rawBase === '' || rawBase === '/' ? '' : `/${rawBase.replace(/^\/+|\/+$/g, '')}`;
const site = (process.env.SITE_URL ?? 'https://kydrahul.github.io').replace(/\/+$/, '');

const routeUrl = (dir) => (base ? (dir ? `${base}/${dir}/` : `${base}/`) : dir ? `/${dir}/` : '/');

const routes = [
  { id: 'overview', dir: '', file: 'index.html' },
  { id: 'methodology', dir: 'methodology', file: 'methodology/index.html' },
];

const checks = [];
function check(name, condition, detail = '') {
  checks.push({ name, ok: Boolean(condition), detail });
}
function exists(rel) {
  return fs.existsSync(path.join(dist, rel));
}
function attr(tag, name) {
  const m = tag.match(new RegExp(`\\b${name}="([^"]*)"`));
  return m ? m[1] : '';
}
function anchorsWithClass(html, cls) {
  return [...html.matchAll(/<a\b[^>]*>/g)]
    .map((m) => m[0])
    .filter((t) => attr(t, 'class').split(/\s+/).includes(cls));
}
function decodeEntities(s) {
  return s
    .replace(/&nbsp;/g, ' ')
    .replace(/&amp;/g, '&')
    .replace(/&lt;/g, '<')
    .replace(/&gt;/g, '>')
    .replace(/&quot;/g, '"')
    .replace(/&#39;|&#x27;|&apos;/g, "'");
}
function toPlain(html) {
  const stripped = html
    .replace(/<script[\s\S]*?<\/script>/gi, ' ')
    .replace(/<style[\s\S]*?<\/style>/gi, ' ')
    .replace(/<[^>]+>/g, ' ');
  return decodeEntities(stripped).replace(/\s+/g, ' ').trim();
}
function walk(dir) {
  return fs.readdirSync(dir, { withFileTypes: true }).flatMap((e) => {
    const full = path.join(dir, e.name);
    return e.isDirectory() ? walk(full) : [full];
  });
}

/* ------------------------------------------------------------------ */
/* 0. Load the two routes and confirm removed routes are gone          */
/* ------------------------------------------------------------------ */
const pages = new Map();
for (const route of routes) {
  const full = path.join(dist, route.file);
  if (!fs.existsSync(full)) {
    pages.set(route.id, null);
    continue;
  }
  const html = fs.readFileSync(full, 'utf8');
  const ids = new Set([...html.matchAll(/\bid="([^"]+)"/g)].map((m) => m[1]));
  pages.set(route.id, { ...route, html, ids, plain: toPlain(html), url: routeUrl(route.dir) });
}
const missingPages = routes.filter((r) => !pages.get(r.id)).map((r) => r.file);
check('Both pages are built (landing overview + Method & Evidence)', missingPages.length === 0, missingPages.join(', '));
if (missingPages.length) {
  print();
  process.exit(1);
}
const page = (id) => pages.get(id);
const allPages = [...pages.values()];
const idsByFile = new Map(allPages.map((p) => [p.file, p.ids]));
const landing = page('overview');
const methodologyPage = page('methodology');

const htmlFiles = exists('.') ? walk(dist).filter((f) => f.endsWith('.html')).map((f) => path.relative(dist, f).replace(/\\/g, '/')).sort() : [];
const removedRoutes = ['results/index.html', 'extended-analysis/index.html', 'counterfactuals/index.html', 'reproducibility/index.html', 'paper/index.html'];
check(
  'Only the two pages exist in dist/; the five removed routes are absent',
  htmlFiles.length === 2 && routes.every((r) => htmlFiles.includes(r.file)) && removedRoutes.every((f) => !htmlFiles.includes(f)),
  htmlFiles.join(', '),
);

/* ------------------------------------------------------------------ */
/* 1. Required sections and anchors on each page                       */
/* ------------------------------------------------------------------ */
const requiredIds = {
  overview: ['top', 'main', 'primer', 'primer-title', 'how-it-works', 'how-it-works-title', 'findings', 'findings-title', 'evidence-graphs', 'evidence-graphs-title', 'graph-1', 'graph-2', 'graph-3', 'scope', 'scope-title', 'go-deeper', 'go-deeper-title'],
  methodology: ['top', 'main', 'page-title', 'motivation-detail', 'motivation-title', 'methodology', 'methodology-title', 'model-pipeline', 'sign-condition', 'experimental-design', 'derivations', 'derivations-title', 'evidence', 'evidence-title', 'evidence-baseline', 'evidence-figures', 'fig-1', 'fig-3', 'fig-4', 'limitations', 'limitations-title', 'future-title'],
};
for (const p of allPages) {
  const missing = requiredIds[p.id].filter((id) => !p.ids.has(id));
  check(`${p.url} has all ${requiredIds[p.id].length} required section ids`, missing.length === 0, missing.join(', '));
}

const uniqueIds = ['motivation-detail', 'methodology', 'model-pipeline', 'sign-condition', 'experimental-design', 'derivations', 'evidence', 'limitations', 'future-title', 'fig-1', 'fig-3', 'fig-4'];
const dupIds = uniqueIds.filter((id) => allPages.reduce((n, p) => n + p.html.split(`id="${id}"`).length - 1, 0) !== 1);
check('Detail landmarks and figure ids appear on exactly one page each', dupIds.length === 0, dupIds.join(', '));

const orderIds = ['top', 'primer', 'how-it-works', 'findings', 'evidence-graphs', 'scope', 'go-deeper'];
const positions = orderIds.map((id) => landing.html.indexOf(`id="${id}"`));
check(
  'Landing sections follow Hero → intro → one diagram → findings → graphs → scope → links',
  positions.every((pos, i) => pos > 0 && (i === 0 || pos > positions[i - 1])),
  orderIds.join(' → '),
);
check(
  'Landing has no data tables and no figure-card gallery',
  !/<table\b/.test(landing.html) && !/class="fig-card/.test(landing.html),
  '',
);

const inPageBroken = [];
let inPageTotal = 0;
for (const p of allPages) {
  const hrefs = [...p.html.matchAll(/href="#([^"]*)"/g)].map((m) => m[1]);
  inPageTotal += hrefs.length;
  for (const anchor of hrefs) {
    if (!anchor || !p.ids.has(anchor)) inPageBroken.push(`${p.url}#${anchor}`);
  }
}
check(`All ${inPageTotal} in-page anchors resolve to an id on the same page`, inPageBroken.length === 0, [...new Set(inPageBroken)].join(', '));

/* ------------------------------------------------------------------ */
/* 2. Header, footer and cross-page links                              */
/* ------------------------------------------------------------------ */
const paperPdfUrl = `${base}/assets/docs/main.pdf`;
const repoUrl = 'https://github.com/kydrahul/oran-safety-shields';
const expectedNavUrls = [routeUrl(''), routeUrl('methodology')];

for (const p of allPages) {
  const header = (p.html.match(/<header class="site-header"[\s\S]*?<\/header>/) || [''])[0];
  const navLinks = anchorsWithClass(header, 'nav-link');
  const buttons = anchorsWithClass(header, 'btn-header');
  const navUrls = navLinks.map((t) => attr(t, 'href'));
  const navPlain = toPlain(header);
  const ghBtn = buttons.find((t) => attr(t, 'href') === repoUrl);
  const linkOk = (t) => t && attr(t, 'target') === '_blank' && attr(t, 'rel').split(/\s+/).includes('noopener');
  const navOk =
    navLinks.length === 2 &&
    expectedNavUrls.every((u) => navUrls.includes(u)) &&
    navPlain.includes('Overview') &&
    navPlain.includes('Method & Evidence') &&
    buttons.length === 1 &&
    linkOk(ghBtn) &&
    !header.includes(paperPdfUrl) &&
    !toPlain(header).toLowerCase().includes('paper pdf') &&
    header.includes('brand-text') &&
    !header.includes('brand-mark') &&
    !header.includes('brand-icon');
  check(`${p.url}: header has 2 page links, a GitHub link, no PDF link, and no brand icon`, navOk, `${navUrls.join(', ')} | ${buttons.map((t) => attr(t, 'href')).join(', ')}`);

  const activeNav = navLinks.filter((t) => attr(t, 'class').split(/\s+/).includes('is-active'));
  const activeBtn = buttons.filter((t) => attr(t, 'class').split(/\s+/).includes('is-active'));
  check(
    `${p.url}: header marks only the current page active`,
    activeNav.length === 1 && attr(activeNav[0], 'href') === p.url && attr(activeNav[0], 'aria-current') === 'page' && activeBtn.length === 0,
    `activeNav=${activeNav.length} activeBtn=${activeBtn.length}`,
  );

  const footer = (p.html.match(/<footer class="site-footer[^"]*"[\s\S]*?<\/footer>/) || [''])[0];
  const footerHrefs = [...footer.matchAll(/<a\b[^>]*>/g)].map((m) => attr(m[0], 'href'));
  const footerNeeds = [...expectedNavUrls, `${base}/assets/docs/REPORT.md`, repoUrl];
  check(
    `${p.url}: footer links to both pages, the V1 report and GitHub, with no PDF link`,
    footerNeeds.every((h) => footerHrefs.includes(h)) && !footer.includes(paperPdfUrl) && !toPlain(footer).toLowerCase().includes('paper pdf'),
    footerNeeds.filter((h) => !footerHrefs.includes(h)).join(', '),
  );
  check(
    `${p.url}: footer uses the warm beige tone`,
    footer.includes('site-footer--beige'),
    '',
  );
}

function resolveLocal(url) {
  let [pathAndQuery, hash = ''] = url.split('#');
  const pathname = pathAndQuery.split('?')[0];
  if (!pathname.startsWith('/')) return { error: 'relative URL' };
  let rel;
  if (base) {
    if (pathname === base || pathname === `${base}/`) rel = 'index.html';
    else if (pathname.startsWith(`${base}/`)) rel = pathname.slice(base.length + 1);
    else return { error: 'outside configured base path' };
  } else {
    rel = pathname.slice(1);
  }
  try {
    rel = decodeURIComponent(rel);
  } catch {
    /* keep raw */
  }
  if (rel === '') rel = 'index.html';
  if (rel.endsWith('/')) rel += 'index.html';
  else if (!/\.[a-z0-9]+$/i.test(rel)) rel += '/index.html';
  return { rel, hash };
}

const referencedFiles = new Set();
const localErrors = [];
const crossAnchors = [];
let localTotal = 0;
for (const p of allPages) {
  const urls = [
    ...[...p.html.matchAll(/\b(?:src|href)="([^"]+)"/g)].map((m) => m[1]),
    ...[...p.html.matchAll(/\bsrcset="([^"]+)"/g)].flatMap((m) => m[1].split(',').map((s) => s.trim().split(/\s+/)[0])),
  ].filter((u) => !/^(?:https?:|mailto:|tel:|data:|javascript:)/i.test(u) && !u.startsWith('#'));
  for (const url of urls) {
    localTotal += 1;
    const res = resolveLocal(url);
    if (res.error) {
      localErrors.push(`${p.url} → ${url} (${res.error})`);
      continue;
    }
    referencedFiles.add(res.rel);
    if (!exists(res.rel)) {
      localErrors.push(`${p.url} → ${url} (missing ${res.rel})`);
      continue;
    }
    if (res.hash) {
      crossAnchors.push(url);
      const targetIds = idsByFile.get(res.rel);
      if (!targetIds) localErrors.push(`${p.url} → ${url} (hash target is not an HTML page)`);
      else if (!targetIds.has(res.hash)) localErrors.push(`${p.url} → ${url} (missing anchor #${res.hash})`);
    }
  }
}
check(`All ${localTotal} local src/href references across both pages resolve in dist/ (incl. cross-page anchors)`, localErrors.length === 0, [...new Set(localErrors)].slice(0, 8).join(' | '));
check('Cross-page deep links into Method & Evidence are used and resolve', crossAnchors.length >= 3, `${crossAnchors.length} hashed links`);

if (base) {
  check(`All internal links stay inside the configured base path (${base})`, localErrors.every((e) => !e.includes('outside configured base path')), '');
} else {
  check(
    'Links are root-relative when BASE_PATH=/',
    allPages.every((p) => !p.html.includes('/oran-safety-shields/')) && landing.html.includes('href="/methodology/"') && /(?:href|src)="\/(?:assets|_astro|favicon\.svg)/.test(landing.html),
    '',
  );
}

check(
  'Landing links to Method & Evidence and the repository, with no paper PDF',
  landing.html.includes(`href="${routeUrl('methodology')}"`) && landing.html.includes(`href="${repoUrl}"`) && !landing.html.includes(paperPdfUrl) && !landing.html.includes('.pdf'),
  '',
);
check(
  'Method & Evidence links to the V1 report and the repository, with no paper PDF',
  methodologyPage.html.includes(`href="${base}/assets/docs/REPORT.md"`) && methodologyPage.html.includes(`href="${repoUrl}"`) && !methodologyPage.html.includes(paperPdfUrl) && !methodologyPage.html.includes('.pdf'),
  '',
);

/* ------------------------------------------------------------------ */
/* 3. Figures: 3 compact graphs on the landing, 3 paper figures on detail */
/* ------------------------------------------------------------------ */
const paperFigures = ['assets/paper/fig1.png', 'assets/paper/fig2.png', 'assets/paper/fig3.png', 'assets/paper/fig4.png'];
const v1Figures = [
  'assets/v1/figures/fig_baseline_rates_ci.png',
  'assets/v1/figures/fig_overshoot_abs_hist.png',
  'assets/v1/figures/fig_overshoot_norm_hist.png',
  'assets/v1/figures/fig_mac_scaling_factor_dist.png',
  'assets/v1/figures/fig_incremental_latency_dist.png',
  'assets/v1/figures/fig_overshoot_summary_by_rho.png',
  'assets/v1/figures/fig_overshoot_distributions_by_rho.png',
  'assets/v1/figures/fig_counterfactual_scenario_rates.png',
  'assets/v1/figures/fig_attribution_breakdown.png',
  'assets/v1/figures/fig_stale_information_contribution.png',
];
const landingGraphFiles = [
  'assets/paper/fig2.png',
  'assets/v1/figures/fig_incremental_latency_dist.png',
  'assets/v1/figures/fig_overshoot_summary_by_rho.png',
];
const detailFigureFiles = ['assets/paper/fig1.png', 'assets/paper/fig3.png', 'assets/paper/fig4.png'];

check('Four paper figure files exist', paperFigures.every((f) => exists(f)), paperFigures.filter((f) => !exists(f)).join(', '));
check('All ten Version 1 figure files exist', v1Figures.every((f) => exists(f)), v1Figures.filter((f) => !exists(f)).join(', '));

const imgTags = allPages.flatMap((p) => [...p.html.matchAll(/<img\b[^>]*>/g)].map((m) => ({ page: p.id, tag: m[0], src: attr(m[0], 'src') })));
const imgSrcs = imgTags.map((i) => i.src);
check('Exactly six content images are rendered (3 landing graphs + 3 detail figures)', imgTags.length === 6, `found ${imgTags.length}`);
check(
  'Every <img> has non-empty alt, width and height',
  imgTags.every((i) => /\balt="[^"]+"/.test(i.tag) && /\bwidth="\d+"/.test(i.tag) && /\bheight="\d+"/.test(i.tag)),
  imgTags.filter((i) => !(/\balt="[^"]+"/.test(i.tag) && /\bwidth="\d+"/.test(i.tag) && /\bheight="\d+"/.test(i.tag))).length + ' non-compliant',
);

const landingImgs = imgTags.filter((i) => i.page === 'overview').map((i) => i.src);
const detailImgs = imgTags.filter((i) => i.page === 'methodology').map((i) => i.src);
check(
  'Landing renders exactly the three compact graphs (paper Fig. 2, V1.5, V1.6)',
  landingImgs.length === 3 && landingGraphFiles.every((f) => landingImgs.some((s) => s.endsWith(`/${f}`))),
  landingImgs.join(', '),
);
check(
  'Method & Evidence renders exactly three paper figures (Figs. 1, 3, 4)',
  detailImgs.length === 3 && detailFigureFiles.every((f) => detailImgs.some((s) => s.endsWith(`/${f}`))),
  detailImgs.join(', '),
);

const graphCards = (landing.html.match(/<figure class="graph-card"/g) || []).length;
const graphZooms = (landing.html.match(/class="graph-zoom"/g) || []).length;
check(
  'Landing graph cards are compact, clickable full-size and carry interpretation and conditions',
  graphCards === 3 &&
    graphZooms === 3 &&
    (landing.html.match(/aria-label="Open full-size graph:/g) || []).length === 3 &&
    landing.plain.includes('Click any graph to open it full size') &&
    landing.plain.includes('Conditions') &&
    !landing.html.includes('<details'),
  `cards=${graphCards} zooms=${graphZooms}`,
);
check('Landing keeps no expandable derivation or technical-details blocks', !landing.html.includes('class="fig-details') && !landing.html.includes('fig-details-body'), '');

check(
  'Method & Evidence has exactly three figure cards, each with expandable technical details',
  (methodologyPage.html.match(/<article class="fig-card/g) || []).length === 3 &&
    (methodologyPage.html.match(/<details class="fig-details"/g) || []).length === 3 &&
    (methodologyPage.html.match(/Technical details<\/summary>/g) || []).length === 3 &&
    methodologyPage.plain.includes('Paper figure'),
  `cards=${(methodologyPage.html.match(/<article class="fig-card/g) || []).length}`,
);

/* ------------------------------------------------------------------ */
/* 4. Downloadable documents, assets and release data                  */
/* ------------------------------------------------------------------ */
const documents = ['assets/docs/REPORT.md', 'assets/data/validation_report.json', 'assets/data/statistical_report.json'];
const datasets = [
  'assets/data/per_agent_rho_stats.csv',
  'assets/data/attribution_stats.csv',
  'assets/data/attribution_scenarios.csv',
  'assets/data/per_agent_per_seed.csv',
  'assets/data/baseline_original_per_seed.csv',
  'assets/data/per_agent_violations.csv',
  'assets/data/config_v1.json',
  'assets/data/run_metadata.json',
  'assets/data/environment.json',
  'assets/data/validation_log.txt',
  'assets/data/run_log.txt',
];
const allDownloads = [...documents, ...datasets];
const missingDownloads = allDownloads.filter((f) => !exists(f));
check(`All ${allDownloads.length} bundled documents and research datasets exist in dist/`, missingDownloads.length === 0, missingDownloads.join(', '));
const emptyDownloads = allDownloads.filter((f) => exists(f) && fs.statSync(path.join(dist, f)).size === 0);
check('No bundled document or dataset is empty', emptyDownloads.length === 0, emptyDownloads.join(', '));
check(
  'Version 1 report is linked from the pages; unpublished paper PDF and raw datasets stay unlinked',
  referencedFiles.has('assets/docs/REPORT.md') && !referencedFiles.has('assets/docs/main.pdf') && datasets.every((f) => !referencedFiles.has(f)),
  '',
);

const pdfFiles = exists('.') ? walk(dist).filter((f) => f.toLowerCase().endsWith('.pdf')).map((f) => path.relative(dist, f).replace(/\\/g, '/')) : [];
check(
  'Unpublished paper PDF is absent from dist/ and no page links to or mentions a paper PDF',
  pdfFiles.length === 0 && allPages.every((p) => !p.html.includes(paperPdfUrl) && !p.html.includes('.pdf') && !p.plain.toLowerCase().includes('paper pdf')),
  pdfFiles.join(', '),
);

let valReport = null;
try {
  valReport = JSON.parse(fs.readFileSync(path.join(dist, 'assets/data/validation_report.json'), 'utf8'));
} catch {
  /* handled below */
}
check('validation_report.json parses and reports 25/25 passed', valReport && valReport.ok === true && valReport.n_passed === 25 && valReport.n_checks === 25, valReport ? `${valReport.n_passed}/${valReport.n_checks}, ok=${valReport.ok}` : 'unreadable');

/* ------------------------------------------------------------------ */
/* 5. Landing content                                                  */
/* ------------------------------------------------------------------ */
const heroHtml = (landing.html.match(/<section class="hero"[\s\S]*?<\/section>/) || [''])[0];
const heroAnchors = [...heroHtml.matchAll(/<a\b[^>]*>/g)].map((m) => attr(m[0], 'href'));
check(
  'Hero keeps the full title, subtitle, IEEE MAPCON 2026 and paper m36783, authors and affiliation',
  landing.plain.includes('Factored vs. Centralised Safety Shields in O-RAN Slicing') &&
    landing.plain.includes('A Fairness–Cost Trade-off under Correlated Demand') &&
    !landing.plain.includes('IEICE') &&
    landing.plain.includes('IEEE MAPCON 2026') &&
    landing.plain.includes('Paper m36783') &&
    !landing.plain.includes('Presented') &&
    !landing.plain.includes('Accepted for presentation') &&
    ['Rahul Barma', 'Palak Vastrakar', 'Dr. Punya P. Paltani', 'Data Science & AI', 'Computer Science & Engineering', 'Science and Mathematics', 'IIIT Naya Raipur', 'Raipur, India'].every((s) => landing.plain.includes(s)),
  '',
);
check(
  'Hero actions are GitHub and Explore the findings, with no PDF action',
  heroAnchors.length === 2 &&
    heroAnchors.includes(repoUrl) &&
    heroAnchors.includes('#findings') &&
    !heroAnchors.includes(paperPdfUrl) &&
    !heroHtml.includes('Read the paper') &&
    heroHtml.includes('GitHub') &&
    heroHtml.includes('Explore the findings') &&
    heroHtml.includes('target="_blank"') &&
    heroHtml.includes('rel="noopener"'),
  heroAnchors.join(', '),
);
check('Hero carries no headline metric panel', !/\d+(?:\.\d+)?%/.test(toPlain(heroHtml)) && !/\bmetrics?\b/i.test(heroHtml), '');
check(
  'Hero is a clean beige type field with no decorative signal, rings, dot, tower or figure',
  heroHtml.includes('hero-title') &&
    heroHtml.includes('hero-kicker') &&
    heroHtml.includes('hero-people') &&
    heroHtml.includes('hero-actions') &&
    !heroHtml.includes('hero-field') &&
    !heroHtml.includes('class="rings"') &&
    !heroHtml.includes('hero-dot') &&
    !heroHtml.includes('tower') &&
    !heroHtml.includes('side-waves') &&
    !heroHtml.includes('radiate') &&
    !heroHtml.includes('dot-pulse') &&
    !heroHtml.includes('@keyframes') &&
    !heroHtml.includes('role="img"') &&
    !/<img\b/.test(heroHtml),
  '',
);

check(
  'Landing uses the warm beige treatment end to end, with no navy blocks',
  landing.html.includes('site-footer--beige') &&
    landing.html.includes('section section--beige') &&
    !landing.html.includes('section--navy') &&
    !landing.html.includes('future-col') &&
    !landing.html.includes('navy-9') &&
    !landing.html.includes('page-masthead'),
  '',
);

const primerHtml = (landing.html.match(/<section[^>]*id="primer"[\s\S]*?<\/section>/) || [''])[0];
check(
  'Intro is a trimmed plain-language orientation with three cards and no figures or results',
  (primerHtml.match(/<li\b[^>]*class="primer-card"/g) || []).length === 3 &&
    primerHtml.includes('The radio access network') &&
    primerHtml.includes('O-RAN and network slicing') &&
    primerHtml.includes('The shared PRB constraint') &&
    primerHtml.includes('safety shield') &&
    primerHtml.includes('href="#how-it-works"') &&
    !/\d+(?:\.\d+)?%/.test(toPlain(primerHtml)) &&
    !/<img\b/.test(primerHtml) &&
    !/<svg\b/.test(primerHtml) &&
    !primerHtml.includes('primer-terms'),
  '',
);

const howHtml = (landing.html.match(/<section[^>]*id="how-it-works"[\s\S]*?<\/section>/) || [''])[0];
check(
  'How it works has one architecture diagram comparing Unshielded, Factored and Joint-QP',
  (howHtml.match(/<figure class="arch"/g) || []).length === 1 &&
    (howHtml.match(/<article class="arch-path /g) || []).length === 3 &&
    howHtml.includes('arch-path--unshielded') &&
    howHtml.includes('arch-path--factored') &&
    howHtml.includes('arch-path--joint') &&
    howHtml.includes('Unshielded allocation') &&
    howHtml.includes('Factored safety shield') &&
    howHtml.includes('Joint-QP safety shield') &&
    howHtml.includes('VR requests 6 PRBs and eMBB requests 5 PRBs') &&
    howHtml.includes('The combined request is 6 + 5 = 11 PRBs') &&
    howHtml.includes(`href="${routeUrl('methodology')}"`),
  '',
);
check('How it works contains no derivations or expandable details', !howHtml.includes('<details') && !howHtml.includes('deriv-list') && !howHtml.includes('fig-details'), '');

const findingsHtml = (landing.html.match(/<section[^>]*id="findings"[\s\S]*?<\/section>/) || [''])[0];
const findingsPlain = toPlain(findingsHtml);
check(
  'Findings highlight 18.37%, 0.00% and 88.65% with plain-English explanations',
  /18\.37\s*%/.test(findingsPlain) &&
    /0\.00\s*%/.test(findingsPlain) &&
    /88\.65\s*%/.test(findingsPlain) &&
    findingsPlain.includes('The factored shield still exceeds the PRB budget in 18.37% of windows') &&
    findingsPlain.includes('None of the') &&
    findingsPlain.includes('eMBB incurs the larger latency penalty'),
  '',
);
check(
  'Findings state conditions, separate paper from V1, and keep the scope caveat',
  landing.plain.includes('Original paper · reproduced by V1') &&
    landing.plain.includes('Original paper · V1 adds intervals') &&
    landing.plain.includes('100 seeds × 200 windows') &&
    landing.plain.includes('Scope of these claims') &&
    landing.plain.includes('structural zero, not a sample estimate') &&
    landing.plain.includes('do not show that centralised projection is always better') &&
    landing.plain.includes('Joint-QP performs no scaling') &&
    findingsHtml.includes(`href="${base}/methodology/#limitations"`),
  '',
);

const graphsHtml = (landing.html.match(/<section[^>]*id="evidence-graphs"[\s\S]*?<\/section>/) || [''])[0];
check(
  'Three compact graph cards carry the three evidence titles, key values and conditions',
  ['Factored violation rate is non-monotone in traffic correlation', 'eMBB incurs the larger incremental MAC latency', 'Overshoot and MAC scaling worsen as traffic correlation increases'].every((s) => graphsHtml.includes(s)) &&
    graphsHtml.includes('3,257 of 3,674 violations (88.65%)') &&
    graphsHtml.includes('2.566 PRBs') &&
    graphsHtml.includes('21.53%') &&
    (graphsHtml.match(/graph-conditions/g) || []).length === 3 &&
    graphsHtml.includes(`href="${base}/methodology/#evidence"`),
  '',
);

const scopeHtml = (landing.html.match(/<section[^>]*id="scope"[\s\S]*?<\/section>/) || [''])[0];
check(
  'Short scope note flags the fixed configuration, structural zero, specific latency metric and link to limits',
  scopeHtml.includes('One fixed configuration') &&
    scopeHtml.includes('structural zero') &&
    scopeHtml.includes('a specific latency metric') &&
    scopeHtml.includes('eight scope limits and seven future directions') &&
    scopeHtml.includes(`href="${base}/methodology/#limitations"`),
  '',
);
check(
  'Landing contains no inline diagrams outside the one architecture figure',
  !/<svg\b/.test(primerHtml) && !/<svg\b/.test(findingsHtml) && !/<svg\b/.test(graphsHtml) && !/<svg\b/.test(scopeHtml),
  '',
);

const deeperHtml = (landing.html.match(/<section[^>]*id="go-deeper"[\s\S]*?<\/section>/) || [''])[0];
check(
  'Landing closes with two links: Method & Evidence and GitHub (plus V1 report download)',
  (deeperHtml.match(/class="link-card"/g) || []).length === 2 &&
    toPlain(deeperHtml).includes('Method & Evidence') &&
    toPlain(deeperHtml).includes('Code, data and Version 1 report') &&
    !toPlain(deeperHtml).includes('Read the paper') &&
    deeperHtml.includes(`href="${routeUrl('methodology')}"`) &&
    !deeperHtml.includes(paperPdfUrl) &&
    !deeperHtml.includes('.pdf') &&
    deeperHtml.includes(`href="${repoUrl}"`) &&
    deeperHtml.includes(`href="${base}/assets/docs/REPORT.md"`),
  '',
);
check('Landing stays concise (under 2,600 plain words)', landing.plain.split(/\s+/).length < 2600, `${landing.plain.split(/\s+/).length} words`);

/* ------------------------------------------------------------------ */
/* 6. Method & Evidence detail page content                            */
/* ------------------------------------------------------------------ */
check(
  'Detail keeps motivation, four research questions, tensions and glossary',
  methodologyPage.plain.includes('Questions the project asks') &&
    (methodologyPage.html.match(/class="rq-item"/g) || []).length === 4 &&
    (methodologyPage.html.match(/<article class="tension"/g) || []).length === 3 &&
    methodologyPage.html.includes('class="glossary"'),
  '',
);

const configTable = (methodologyPage.html.match(/<table\b[^>]*>\s*<caption[^>]*>Locked baseline configuration[\s\S]*?<\/table>/) || [''])[0];
const configRows = (configTable.match(/<tr\b/g) || []).length;
check(
  'Detail keeps the system pipeline, four model cards, sign condition and 13-row config table',
  (methodologyPage.html.match(/<article class="model-card"/g) || []).length === 4 &&
    configRows === 13 &&
    methodologyPage.ids.has('model-pipeline') &&
    methodologyPage.ids.has('sign-condition') &&
    methodologyPage.ids.has('experimental-design') &&
    methodologyPage.plain.includes('Lindley queue and mean sojourn latency') &&
    methodologyPage.plain.includes('Correlated bursty demand') &&
    methodologyPage.plain.includes('Local cap from mixed-age demand') &&
    methodologyPage.plain.includes('Nearest feasible Joint-QP projection') &&
    methodologyPage.plain.includes('Scaling is proportional; latency is not') &&
    methodologyPage.plain.includes('10,000 seed-level bootstrap resamples'),
  `config rows=${configRows}`,
);
check(
  'Detail keeps the three expandable derivations and their equations',
  (methodologyPage.html.match(/<details class="fig-details deriv"/g) || []).length === 3 &&
    methodologyPage.plain.includes('Why factored caps can exceed the shared budget') &&
    methodologyPage.plain.includes('How Joint-QP keeps the allocation feasible') &&
    methodologyPage.plain.includes('Why proportional MAC scaling penalises slices unevenly') &&
    methodologyPage.ids.has('derivations'),
  '',
);

const baselineTable = (methodologyPage.html.match(/<table\b[^>]*>\s*<caption[^>]*>Table: baseline shield comparison[\s\S]*?<\/table>/) || [''])[0];
const baselineRows = (baselineTable.match(/<tbody[^>]*>[\s\S]*?<\/tbody>/) || [''])[0];
check(
  'Detail keeps the baseline table at ρ = 0.8 with all three conditions and headline values',
  methodologyPage.plain.includes('Baseline performance at ρ = 0.8') &&
    (baselineRows.match(/<tr\b/g) || []).length === 3 &&
    baselineTable.includes('Unshielded (greedy q/k)') &&
    baselineTable.includes('Factored (per-agent, lag-2 cross)') &&
    baselineTable.includes('Joint-QP (feasible projection)') &&
    baselineTable.includes('22.88%') &&
    baselineTable.includes('18.37%') &&
    baselineTable.includes('0.00%') &&
    baselineTable.includes('88.65%') &&
    baselineTable.includes('structural zero'),
  `baseline rows=${(baselineRows.match(/<tr\b/g) || []).length}`,
);
check(
  'Detail shows exactly three paper figures with titles, interpretation and details',
  ['Budget violations and latency across shielding conditions', 'Penalty direction follows the spectral-efficiency ratio', 'Violations and directional bias persist across traffic models'].every((s) => methodologyPage.plain.includes(s)) &&
    methodologyPage.plain.includes('Budget violations and latency across shielding conditions') &&
    methodologyPage.html.includes('Caption–content note') &&
    methodologyPage.plain.includes('Where the remaining evidence is reported') &&
    methodologyPage.plain.includes('ten Version 1 figures') &&
    !methodologyPage.plain.includes('Published paper'),
  '',
);
check('Detail has only the config and baseline tables (no supplementary or raw-data tables)', (methodologyPage.html.match(/<table\b/g) || []).length === 2, `tables=${(methodologyPage.html.match(/<table\b/g) || []).length}`);

check(
  'Limitations live only on the detail page with eight scope limits and seven future directions',
  (methodologyPage.html.match(/<li\b[^>]*class="limit"/g) || []).length === 8 &&
    (methodologyPage.html.match(/<li\b[^>]*class="future-item"/g) || []).length === 7 &&
    methodologyPage.plain.includes('Eight scope limits') &&
    methodologyPage.plain.includes('Open directions for future work') &&
    methodologyPage.plain.includes('What would change the conclusion?') &&
    !landing.html.includes('id="limitations"'),
  '',
);

check(
  'No reproducibility commands, copy buttons or counterfactual pages remain on the site',
  allPages.every((p) => !p.html.includes('data-copy=') && !p.html.includes('navigator.clipboard') && !p.plain.includes('python -m sim.reproduce') && !p.ids.has('counterfactuals') && !p.ids.has('reproducibility')),
  '',
);

/* ------------------------------------------------------------------ */
/* 7. Math, metadata, bundled assets and withholds                     */
/* ------------------------------------------------------------------ */
const katexErrors = allPages.reduce((n, p) => n + (p.html.match(/katex-error/g) || []).length, 0);
const katexNodes = allPages.reduce((n, p) => n + (p.html.match(/class="katex"/g) || []).length, 0);
const landingKatex = (landing.html.match(/class="katex"/g) || []).length;
const detailKatex = (methodologyPage.html.match(/class="katex"/g) || []).length;
check('No KaTeX parse errors in either rendered page', katexErrors === 0, `${katexErrors} errors`);
check('KaTeX formulas render on both pages (at least 80 nodes total)', katexNodes >= 80 && landingKatex >= 25 && detailKatex >= 45, `total=${katexNodes} landing=${landingKatex} detail=${detailKatex}`);

const metaErrors = [];
const titles = [];
for (const p of allPages) {
  const title = decodeEntities((p.html.match(/<title>([^<]+)<\/title>/) || [])[1] || '').trim();
  titles.push(title);
  const desc = attr((p.html.match(/<meta name="description"[^>]*>/) || [''])[0], 'content');
  const canonical = attr((p.html.match(/<link rel="canonical"[^>]*>/) || [''])[0], 'href');
  const expectedCanonical = `${site}${p.url}`;
  if (!title) metaErrors.push(`${p.url}: empty title`);
  if (!desc || desc.length < 40) metaErrors.push(`${p.url}: weak description`);
  if (canonical !== expectedCanonical) metaErrors.push(`${p.url}: canonical ${canonical} ≠ ${expectedCanonical}`);
  if (!p.html.includes('<html lang="en"') || !p.html.includes('name="viewport"')) metaErrors.push(`${p.url}: lang/viewport missing`);
  if (!p.html.includes('application/ld+json')) metaErrors.push(`${p.url}: JSON-LD missing`);
  if ((p.html.match(/<h1\b/g) || []).length !== 1) metaErrors.push(`${p.url}: ${(p.html.match(/<h1\b/g) || []).length} h1 tags`);
}
check('Each page has lang, viewport, a unique title, description, canonical URL, JSON-LD and one h1', metaErrors.length === 0 && new Set(titles).size === titles.length, metaErrors.join(' | ') || `duplicate titles: ${titles.length - new Set(titles).size}`);

const placeholderPages = allPages.filter((p) => /\bTODO\b|\bTBD\b|lorem ipsum/i.test(p.html)).map((p) => p.url);
check('No placeholder text (TODO/TBD/Lorem ipsum) remains on any page', placeholderPages.length === 0, placeholderPages.join(', '));

const astroDir = path.join(dist, '_astro');
const cssFiles = fs.existsSync(astroDir) ? fs.readdirSync(astroDir).filter((f) => f.endsWith('.css')) : [];
const cssText = cssFiles.map((f) => fs.readFileSync(path.join(astroDir, f), 'utf8')).join('\n');
check('KaTeX stylesheet is bundled', cssText.includes('.katex') && cssText.includes('KaTeX_Main'), '');
check('Local variable fonts are bundled (Inter, Newsreader, JetBrains Mono)', ['inter-', 'newsreader-', 'jetbrains-mono-'].every((p) => fs.readdirSync(astroDir).some((f) => f.startsWith(p))), '');
check('Approach colour tokens are defined in the bundled stylesheet', ['--unshielded:', '--factored:', '--joint:'].every((t) => cssText.includes(t)), '');
check('Warm beige tokens for the landing page are defined in the bundled stylesheet', ['--sand-100:', '--sand-200:', '--sand-300:', '--umber-600:', '--umber-700:'].every((t) => cssText.includes(t)), '');
const remoteTags = allPages.flatMap((p) =>
  [...p.html.matchAll(/<(?:script|link)\b[^>]*>/gi)]
    .map((m) => m[0])
    .filter((t) => /\b(?:src|href)="https?:\/\//i.test(t) && !/\brel="canonical"/i.test(t)),
);
check('No remote CDN dependencies in any page', remoteTags.length === 0, [...new Set(remoteTags)].slice(0, 4).join(' '));

// Citation is withheld until the proceedings are published. The draft file must stay out of dist.
// The draft stays local only, so validate its contents when it is present in this workspace.
const withheldBib = path.join(root, 'withheld', 'citation.bib');
const withheldPresent = fs.existsSync(withheldBib);
const withheldText = withheldPresent ? fs.readFileSync(withheldBib, 'utf8') : '';
check(
  'Draft citation.bib is withheld from the site and invents no DOI, arXiv or page fields',
  !exists('assets/docs/citation.bib') &&
    (!withheldPresent ||
      (withheldText.includes('@inproceedings{barma2026factored') &&
        !/\b(?:doi|eprint|arxiv|pages)\s*=/i.test(withheldText))),
  '',
);
check(
  'No page publishes a citation or BibTeX while the proceedings are unpublished',
  allPages.every((p) => !p.html.includes('citation.bib') && !p.html.includes('@inproceedings') && !p.ids.has('citation') && !p.ids.has('bibtex')),
  '',
);

// No stale single-page cross references remain.
const staleRefs = [];
for (const p of allPages) {
  const m = p.plain.match(/Section 0\d|next section|previous section|in Section 05|in Section 06/g);
  if (m) staleRefs.push(`${p.url}: ${[...new Set(m)].join(', ')}`);
}
check('No stale single-page section cross-references remain', staleRefs.length === 0, staleRefs.join(' | '));

/* ------------------------------------------------------------------ */
/* Report                                                              */
/* ------------------------------------------------------------------ */
function print() {
  const failed = checks.filter((c) => !c.ok);
  console.log(`\nSite verification (base: ${base || '/'}, site: ${site})`);
  for (const c of checks) {
    console.log(`  ${c.ok ? 'PASS' : 'FAIL'}  ${c.name}${!c.ok && c.detail ? `  -> ${c.detail}` : ''}`);
  }
  console.log(`\n${checks.length - failed.length}/${checks.length} checks passed.`);
  if (failed.length) {
    console.error(`\n${failed.length} check(s) FAILED:`);
    for (const f of failed) console.error(`  - ${f.name}${f.detail ? `: ${f.detail}` : ''}`);
  }
}
print();
process.exit(checks.some((c) => !c.ok) ? 1 : 0);
