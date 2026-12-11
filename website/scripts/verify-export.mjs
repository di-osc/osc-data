import assert from 'node:assert/strict'
import { once } from 'node:events'
import { access, readFile } from 'node:fs/promises'
import { basePath, siteUrl } from '../deployment.mjs'
import { createPagefindClient } from '../src/search/pagefind.js'
import { createStaticServer } from './serve-static.mjs'

const out = new URL('../out/', import.meta.url)
const read = path => readFile(new URL(path, out), 'utf8')
const expectedRoutes = [
    '/', '/docs/text/', '/docs/image/', '/docs/audio/', '/docs/video/',
    '/docs/audio/streaming/', '/docs/audio/annotations/', '/docs/audio/database/',
    '/docs/audio/api/', '/docs/audio/rust/',
]
const absolute = path => new URL(`${basePath}${path}`, siteUrl).href

const sitemap = await read('sitemap.xml')
assert.deepEqual(
    [...sitemap.matchAll(/<loc>(.*?)<\/loc>/g)].map(match => match[1]).sort(),
    expectedRoutes.map(absolute).sort(),
)
assert.ok((await read('robots.txt')).includes(`Sitemap: ${absolute('/sitemap.xml')}`))
await access(new URL('.nojekyll', out))

const manifest = JSON.parse(await read('manifest.webmanifest'))
assert.equal(manifest.name, 'osc-data')
for (const path of [manifest.start_url, manifest.scope]) {
    assert.equal(new URL(path, absolute('/manifest.webmanifest')).href, absolute('/'))
}

const pages = new Map(await Promise.all(expectedRoutes.map(async route =>
    [route, await read(`${route.slice(1)}index.html`)]
)))
const landing = pages.get('/')
const primaryNav = landing.match(/<nav\b[^>]*aria-label="文档导航"[^>]*>[\s\S]*?<\/nav>/)?.[0] ?? ''
assert.ok(primaryNav, 'Missing primary documentation navigation')
assert.doesNotMatch(primaryNav, /<select\b/, 'Primary navigation must use visible links')
for (const route of ['/docs/text/', '/docs/image/', '/docs/audio/', '/docs/video/']) {
    assert.ok(landing.includes(`href="${basePath}${route}"`), `Missing landing link to ${route}`)
    assert.ok(primaryNav.includes(`href="${basePath}${route}"`), `Missing primary navigation link to ${route}`)
}
assert.ok(landing.includes(`href="${basePath}/manifest.webmanifest"`))
assert.ok(landing.includes(`src="${basePath}/_next/`))
const audio = pages.get('/docs/audio/')
for (const route of expectedRoutes.filter(route => route.startsWith('/docs/audio/') && route !== '/docs/audio/')) {
    assert.ok(audio.includes(`href="${basePath}${route}"`), `Missing audio guide link to ${route}`)
}
assert.ok(audio.includes(`src="${basePath}/assets/asr-architecture.svg"`))
assert.ok(audio.includes('<summary>本页目录</summary>'))
assert.ok(pages.get('/docs/audio/api/').includes('href="#audio"'))
assert.ok((await read('404.html')).includes(`href="${basePath}/"`))
const buildId = landing.match(/"buildId":"([^"]+)"/)?.[1]
assert.ok(buildId, 'Missing Next.js build ID')

const assets = new Set()
for (const [route, html] of pages) {
    assert.doesNotMatch(html, /\basr_data\b/, `Legacy import in ${route}`)
    const links = [
        ...[...html.matchAll(/\b(?:href|src)="([/#][^"]*)"/g)].map(match => match[1]),
        ...[...html.matchAll(/\burl\((\/[^"'<>\s)]*)\)/g)].map(match => match[1]),
    ]
    for (const link of links) {
        if (link.startsWith('//')) continue
        const url = new URL(link.replace(/&amp;/g, '&'), absolute(route))
        assert.ok(url.pathname.startsWith(`${basePath}/`), `Unprefixed ${link} in ${route}`)
        const path = url.pathname.slice(basePath.length)
        if (path.startsWith('/_next/') || path.startsWith('/assets/') ||
            path === '/sitemap.xml' || path === '/manifest.webmanifest') {
            assets.add(path)
            continue
        }
        const target = pages.get(path.endsWith('/') ? path : `${path}/`)
        assert.ok(target, `Missing route ${link} in ${route}`)
        if (url.hash) {
            assert.ok(target.includes(`id="${decodeURIComponent(url.hash.slice(1))}"`),
                `Missing anchor ${link} in ${route}`)
        }
    }
}

const server = createStaticServer()
server.listen(0, '127.0.0.1')
await once(server, 'listening')
let index
try {
    const origin = `http://127.0.0.1:${server.address().port}`
    const servedUrl = path => `${origin}${basePath}${path}`
    assert.equal((await fetch(servedUrl('/asr/'))).status, 404, 'Legacy standalone ASR page is still exported')
    for (const [route, html] of pages) {
        const response = await fetch(servedUrl(route))
        assert.equal(response.status, 200, `Missing static route ${route}`)
        assert.equal(await response.text(), html, `Wrong file served for ${route}`)
        if (route !== '/') {
            const slug = route.slice(0, -1)
            const data = await fetch(servedUrl(`/_next/data/${buildId}${slug}.json`))
            assert.equal(data.status, 200, `Missing client navigation data for ${route}`)
            assert.equal((await data.json()).pageProps.slug, slug)
        }
    }
    assets.add('/pagefind/pagefind.js')
    for (const path of assets) {
        const response = await fetch(servedUrl(path))
        assert.equal(response.status, 200, `Missing static asset ${path}`)
        await response.arrayBuffer()
    }

    // Use the actual generated search module and WASM, with the index served at
    // the same mount point used by the browser. Node exercises its worker fallback.
    const { createInstance } = await import(new URL('pagefind/pagefind.js', out))
    index = createInstance({ basePath: servedUrl('/pagefind/'), baseUrl: `${basePath}/` })
    const client = createPagefindClient(async () => index, basePath)
    for (const [query, route] of [
        ['TextStreamSentencizer', '/docs/text/'],
        ['AudioSource', '/docs/audio/'],
        ['Timeline', '/docs/audio/annotations/'],
    ]) {
        const results = await client.search(query)
        const result = results.find(({ url }) => url.split('#')[0] === `${basePath}${route}`)
        assert.ok(result, `No result for "${query}" at ${route}: ${JSON.stringify(results.map(r => r.url))}`)
        const response = await fetch(new URL(result.url, origin))
        assert.equal(response.status, 200, `Search destination does not resolve: ${result.url}`)
        if (result.url.includes('#')) {
            assert.ok((await response.text()).includes(`id="${decodeURIComponent(result.url.split('#')[1])}"`),
                `Search destination anchor does not resolve: ${result.url}`)
        } else {
            await response.body.cancel()
        }
    }
} finally {
    await index?.destroy()
    await new Promise((resolve, reject) => server.close(error => error ? reject(error) : resolve()))
}

console.log(`Verified ${expectedRoutes.length} routes, ${assets.size} static assets and live Pagefind search at ${absolute('/')}`)
