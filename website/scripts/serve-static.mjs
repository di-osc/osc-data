import { createServer } from 'node:http'
import { fileURLToPath } from 'node:url'
import serve from 'serve-handler'
import { basePath } from '../deployment.mjs'

const publicDir = fileURLToPath(new URL('../out/', import.meta.url))

/** Start a static server that exposes out/ at the configured site path.
 * @returns {import('node:http').Server} An HTTP server ready to listen.
 * @example createStaticServer().listen(3000, '127.0.0.1')
 */
export function createStaticServer() {
    return createServer((request, response) => {
        if (!request.url.startsWith(`${basePath}/`)) {
            response.writeHead(404).end()
            return
        }
        request.url = request.url.slice(basePath.length).replace(/\/(?=\?|$)/, '/index.html')
        return serve(request, response, { public: publicDir, cleanUrls: false, directoryListing: false })
    })
}

if (process.argv[1] === fileURLToPath(import.meta.url)) {
    const port = Number(process.env.PORT || 3000)
    createStaticServer().listen(port, '127.0.0.1', () => {
        console.log(`Preview: http://127.0.0.1:${port}${basePath}/`)
    })
}
