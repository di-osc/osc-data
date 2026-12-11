// Shared by Next and the static metadata writer so routes and URLs agree.
export const basePath = process.env.NEXT_PUBLIC_BASE_PATH || ''
export const siteUrl = new URL(process.env.SITE_URL || 'http://localhost:3000')

if (!/^(\/[a-zA-Z0-9._-]+)*$/.test(basePath) ||
    basePath.split('/').some(segment => segment === '.' || segment === '..')) {
    throw new Error('NEXT_PUBLIC_BASE_PATH must be empty or a path like /osc-data (no trailing slash)')
}

if (!['http:', 'https:'].includes(siteUrl.protocol) || siteUrl.href !== `${siteUrl.origin}/`) {
    throw new Error('SITE_URL must be an HTTP(S) origin without a path, e.g. https://di-osc.github.io')
}
