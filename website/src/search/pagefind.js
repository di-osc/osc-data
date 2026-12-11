const basePath = process.env.NEXT_PUBLIC_BASE_PATH || ''

const loadGeneratedPagefind = async attempt => {
    const suffix = attempt === 0 ? '' : `?retry=${attempt}`
    const pagefind = await import(/* webpackIgnore: true */ `${basePath}/pagefind/pagefind.js${suffix}`)
    await pagefind.options({ baseUrl: `${basePath}/` })
    return pagefind
}

const cleanUrl = (url, prefix) => {
    const parts = typeof url === 'string' && url.trim().match(/^(\/(?!\/)[^?#]*)([?#].*)?$/)
    if (!parts) return null

    const [, pathname, suffix = ''] = parts
    const route = pathname.replace(/\/index\.html$/, '/').replace(/\.html$/, '').replace(/\/?$/, '/')
    const alreadyPrefixed = prefix && route.startsWith(`${prefix}/`)
    return `${alreadyPrefixed ? '' : prefix}${route}${suffix}`
}

const normalizeResult = (result, page, prefix) => {
    const url = cleanUrl(page?.url, prefix)

    if (!url) {
        return []
    }

    const title = page?.meta?.title || url
    const subResults = Array.isArray(page?.sub_results) ? page.sub_results : []

    if (!subResults.length) {
        return [{
            id: url,
            url,
            title,
            section: null,
            excerpt: page?.excerpt,
            score: result.score,
        }]
    }

    return subResults.flatMap(subResult => {
        if (!subResult || typeof subResult !== 'object') {
            return []
        }

        const subResultUrl = cleanUrl(subResult.url, prefix)

        if (!subResultUrl) {
            return []
        }

        const isPageHeading = subResult.anchor?.element === 'h1'
        const normalizedUrl = isPageHeading ? url : subResultUrl

        return {
            id: normalizedUrl,
            url: normalizedUrl,
            title,
            section: subResult.anchor && !isPageHeading ? subResult.title : null,
            excerpt: subResult.excerpt,
            score: result.score,
        }
    })
}

// The generated index can return either unprefixed or already mounted URLs.
export const createPagefindClient = (load = loadGeneratedPagefind, prefix = '') => {
    let modulePromise = null
    let attempt = 0

    const getPagefind = () => {
        if (!modulePromise) {
            const loadAttempt = attempt

            modulePromise = Promise.resolve()
                .then(() => load(loadAttempt))
                .then(module => module.default || module)
        }

        return modulePromise
    }

    return {
        async search(query) {
            const normalizedQuery = query.trim()

            if (!normalizedQuery) {
                return []
            }

            const pagefind = await getPagefind()
            const response = await pagefind.search(normalizedQuery)
            const pages = await Promise.all(response.results.map(result => result.data()))

            return response.results.flatMap((result, index) => normalizeResult(result, pages[index], prefix))
        },
        retry() {
            modulePromise = null
            attempt += 1
        },
    }
}

export const pagefindClient = createPagefindClient(loadGeneratedPagefind, basePath)
