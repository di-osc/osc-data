import { readdir, writeFile } from 'node:fs/promises'
import { basePath, siteUrl } from '../deployment.mjs'

const out = new URL('../out/', import.meta.url)
const files = await readdir(out, { recursive: true })
const paths = files
    .filter(file => /(^|\/)index\.html$/.test(file) && file !== '404/index.html')
    .map(file => `/${file.replace(/index\.html$/, '')}`)
    .sort()

if (!paths.includes('/')) {
    throw new Error('Static export is missing out/index.html')
}

const absoluteUrl = path => new URL(`${basePath}${path}`, siteUrl).href
const sitemap = [
    '<?xml version="1.0" encoding="UTF-8"?>',
    '<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">',
    ...paths.map(path => `  <url><loc>${absoluteUrl(path)}</loc></url>`),
    '</urlset>',
    '',
].join('\n')

const manifest = {
    name: 'osc-data',
    short_name: 'osc-data',
    scope: './',
    start_url: './',
    display: 'browser',
    theme_color: '#09a3d5',
}

await Promise.all([
    writeFile(new URL('sitemap.xml', out), sitemap),
    writeFile(new URL('robots.txt', out), `User-agent: *\nAllow: /\nSitemap: ${absoluteUrl('/sitemap.xml')}\n`),
    writeFile(new URL('manifest.webmanifest', out), `${JSON.stringify(manifest, null, 2)}\n`),
    writeFile(new URL('.nojekyll', out), ''),
])
