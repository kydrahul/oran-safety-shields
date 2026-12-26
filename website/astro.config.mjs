import { defineConfig } from 'astro/config';

// Default: GitHub Pages project site at https://kydrahul.github.io/oran-safety-shields/.
// Override with BASE_PATH=/ for a user/organisation root site or a custom domain.
const rawBase = process.env.BASE_PATH ?? '/oran-safety-shields';
const base = rawBase === '' || rawBase === '/' ? '/' : `/${rawBase.replace(/^\/+|\/+$/g, '')}`;

// Origin used for the canonical link and structured data. Override with SITE_URL
// when deploying under another account or a custom domain.
const site = process.env.SITE_URL ?? 'https://kydrahul.github.io';

export default defineConfig({
  site,
  base,
  output: 'static',
  compressHTML: false,
  trailingSlash: 'ignore',
  devToolbar: { enabled: false },
  build: {
    assets: '_astro',
  },
});
