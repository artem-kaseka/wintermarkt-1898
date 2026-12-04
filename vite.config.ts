import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { defineConfig, type Plugin, type ResolvedConfig } from 'vite';

const projectRoot = fileURLToPath(new URL('.', import.meta.url));
const dracoSourceDir = path.resolve(
  projectRoot,
  'node_modules/three/examples/jsm/libs/draco/gltf',
);

const MIME_TYPES: Record<string, string> = {
  '.wasm': 'application/wasm',
  '.js': 'application/javascript; charset=utf-8',
  '.mjs': 'application/javascript; charset=utf-8',
};

function dracoOfflinePlugin(): Plugin {
  let resolvedConfig: ResolvedConfig | null = null;

  return {
    name: 'wintermarkt-draco-offline',

    configResolved(config) {
      resolvedConfig = config;
    },

    configureServer(server) {
      const basePath = (resolvedConfig?.base ?? '/').replace(/\/$/, '');
      const mountPath = `${basePath}/draco`;

      server.middlewares.use(mountPath, (req, res, next) => {
        if (!req.url || (req.method !== 'GET' && req.method !== 'HEAD')) {
          next();
          return;
        }

        const cleanPath = req.url.split('?')[0].replace(/^\/+/, '');
        if (!cleanPath) {
          next();
          return;
        }

        const resolvedFile = path.resolve(dracoSourceDir, cleanPath);
        if (
          !resolvedFile.startsWith(dracoSourceDir + path.sep) ||
          !fs.existsSync(resolvedFile) ||
          !fs.statSync(resolvedFile).isFile()
        ) {
          next();
          return;
        }

        const ext = path.extname(resolvedFile).toLowerCase();
        const stat = fs.statSync(resolvedFile);

        res.statusCode = 200;
        res.setHeader(
          'Content-Type',
          MIME_TYPES[ext] ?? 'application/octet-stream',
        );
        res.setHeader('Content-Length', stat.size);
        res.setHeader('Cache-Control', 'public, max-age=86400');

        if (req.method === 'HEAD') {
          res.end();
          return;
        }

        fs.createReadStream(resolvedFile).pipe(res);
      });
    },

    writeBundle() {
      if (!fs.existsSync(dracoSourceDir)) {
        throw new Error(
          `Draco decoder directory not found at ${dracoSourceDir}. Run npm install first.`,
        );
      }

      const outDir = resolvedConfig?.build.outDir ?? 'dist';
      const targetDir = path.resolve(projectRoot, outDir, 'draco');
      fs.mkdirSync(targetDir, { recursive: true });

      for (const entry of fs.readdirSync(dracoSourceDir, {
        withFileTypes: true,
      })) {
        if (entry.isFile()) {
          fs.copyFileSync(
            path.join(dracoSourceDir, entry.name),
            path.join(targetDir, entry.name),
          );
        }
      }
    },
  };
}

export default defineConfig({
  base: process.env.GITHUB_PAGES === 'true' ? '/wintermarkt-1898/' : '/',
  plugins: [dracoOfflinePlugin()],
  server: {
    host: true,
    port: 5173,
    allowedHosts: true,
  },
  build: {
    target: 'esnext',
    rollupOptions: {
      output: {
        manualChunks(id) {
          if (
            id.includes('/node_modules/three/') ||
            id.includes('\\node_modules\\three\\')
          ) {
            return 'three-vendor';
          }
        },
      },
    },
  },
  optimizeDeps: {
    esbuildOptions: {
      target: 'esnext',
    },
  },
});
