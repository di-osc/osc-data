import { basePath } from './deployment.mjs'

/** @type {import('next').NextConfig} */
const nextConfig = {
    reactStrictMode: true,
    swcMinify: true,
    eslint: {
        ignoreDuringBuilds: true,
    },
    typescript: {
        ignoreBuildErrors: true,
    },
    images: { unoptimized: true },
    basePath,
    trailingSlash: true,
}

export default nextConfig
