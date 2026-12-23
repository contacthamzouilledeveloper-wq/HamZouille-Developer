import express from 'express';
import fs from 'fs';
import path from 'path';
import { execFile } from 'child_process';
import { fileURLToPath } from 'url';
import dotenv from 'dotenv';

dotenv.config();

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const PORT = Number(process.env.PORT || 3000);
const PROJECT_ROOT = path.resolve(__dirname);
const PACKAGE_DIR = path.resolve(PROJECT_ROOT, 'NeuralBooster');
const WORKFLOW_FILE = path.resolve(PROJECT_ROOT, '.github', 'workflows', 'build-windows.yml');

interface PackageFileEntry {
  path: string;
  name: string;
  module: string;
  sizeBytes: number;
  ext: string;
}

function classifyModule(relPath: string): string {
  if (relPath.startsWith('common/')) return 'Commun';
  if (relPath.startsWith('launcher/')) return 'Lanceur (.exe)';
  if (relPath.startsWith('hook_dll/')) return 'Hook DLL (.dll)';
  if (relPath.startsWith('module2_ntc/')) return 'Module 2 · NTC';
  if (relPath.startsWith('module3_neural_rt/')) return 'Module 3 · TensorRT';
  if (relPath.startsWith('module4_upscale_fg/')) return 'Module 4 · Optical Flow';
  if (relPath.startsWith('module5_overlay/')) return 'Module 5 · Overlay ImGui';
  if (relPath.startsWith('.github/') || relPath.startsWith('cmake/') || relPath === 'CMakeLists.txt' || relPath === 'build.bat' || relPath === 'COMPILATION_CLOUD_SANS_VS.bat' || relPath === 'COMPILATION_CLOUD_SANS_VS.ps1') {
    return 'Build & Cloud CI';
  }
  if (relPath.startsWith('profiles/')) return 'Configuration';
  return 'Documentation';
}

function collectFiles(baseDir: string, currentDir = baseDir, acc: PackageFileEntry[] = []): PackageFileEntry[] {
  if (!fs.existsSync(currentDir)) return acc;
  const entries = fs.readdirSync(currentDir, { withFileTypes: true });
  for (const entry of entries) {
    const full = path.join(currentDir, entry.name);
    if (entry.isDirectory()) {
      collectFiles(baseDir, full, acc);
    } else if (entry.isFile()) {
      const stat = fs.statSync(full);
      const rel = path.relative(baseDir, full).replaceAll('\\', '/');
      acc.push({
        path: rel,
        name: entry.name,
        module: classifyModule(rel),
        sizeBytes: stat.size,
        ext: path.extname(entry.name).toLowerCase(),
      });
    }
  }
  return acc.sort((a, b) => a.path.localeCompare(b.path));
}

function resolveSafePackagePath(relPath: string): string | null {
  if (!relPath || relPath.includes('\0')) return null;
  const normalized = path.posix.normalize(relPath.replaceAll('\\', '/')).replace(/^\/+/, '');
  if (!normalized || normalized.startsWith('..') || normalized.includes('/../')) {
    return null;
  }
  const candidate = path.resolve(PACKAGE_DIR, normalized);
  const relToBase = path.relative(PACKAGE_DIR, candidate);
  if (!relToBase || relToBase.startsWith('..') || path.isAbsolute(relToBase)) {
    return null;
  }
  if (!fs.existsSync(candidate)) return null;
  const realBase = fs.realpathSync(PACKAGE_DIR);
  const realCandidate = fs.realpathSync(candidate);
  const realRel = path.relative(realBase, realCandidate);
  if (realRel.startsWith('..') || path.isAbsolute(realRel)) {
    return null;
  }
  return realCandidate;
}

const app = express();

app.get('/api/package', (_req, res) => {
  try {
    const files = collectFiles(PACKAGE_DIR);
    const totalBytes = files.reduce((sum, f) => sum + f.sizeBytes, 0);
    const moduleMap = new Map<string, { name: string; fileCount: number; sizeBytes: number }>();
    for (const file of files) {
      const existing = moduleMap.get(file.module) ?? { name: file.module, fileCount: 0, sizeBytes: 0 };
      existing.fileCount += 1;
      existing.sizeBytes += file.sizeBytes;
      moduleMap.set(file.module, existing);
    }

    res.json({
      packageName: 'NeuralBooster',
      archiveFilename: 'NeuralBooster-Source-et-BuildCloud.zip',
      fileCount: files.length,
      totalBytes,
      hasCloudWorkflow: fs.existsSync(WORKFLOW_FILE),
      serverPlatform: process.platform,
      canCompileWindowsHere: false,
      modules: Array.from(moduleMap.values()),
      files,
    });
  } catch (err) {
    res.status(500).json({ error: 'Impossible de lire le package NeuralBooster.' });
  }
});

app.get('/api/file', (req, res) => {
  const rel = typeof req.query.path === 'string' ? req.query.path : '';
  const download = req.query.download === '1';
  const safePath = resolveSafePackagePath(rel);
  if (!safePath) {
    res.status(404).json({ error: 'Fichier introuvable.' });
    return;
  }
  const stat = fs.statSync(safePath);
  if (!stat.isFile() || stat.size > 2 * 1024 * 1024) {
    res.status(400).json({ error: 'Fichier non lisible.' });
    return;
  }

  if (download) {
    res.download(safePath, path.basename(safePath));
    return;
  }

  const content = fs.readFileSync(safePath, 'utf-8');
  res.json({
    path: rel.replaceAll('\\', '/'),
    name: path.basename(safePath),
    sizeBytes: stat.size,
    content,
  });
});

app.get('/api/download/workflow', (_req, res) => {
  if (!fs.existsSync(WORKFLOW_FILE)) {
    res.status(404).json({ error: 'Workflow introuvable.' });
    return;
  }
  res.download(WORKFLOW_FILE, 'build-windows.yml');
});

app.get('/api/download/zip', (_req, res) => {
  if (!fs.existsSync(PACKAGE_DIR)) {
    res.status(404).json({ error: 'Dossier NeuralBooster introuvable.' });
    return;
  }

  const pyScript = [
    'import os, sys, zipfile, io',
    'src_dir = sys.argv[1]',
    'buf = io.BytesIO()',
    'with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6, allowZip64=False) as zf:',
    '    for root, dirs, files in os.walk(src_dir):',
    '        dirs.sort()',
    '        for f in sorted(files):',
    '            full = os.path.join(root, f)',
    '            rel = os.path.relpath(full, src_dir).replace(os.sep, "/")',
    '            arc = "NeuralBooster/" + rel',
    '            with open(full, "rb") as fp:',
    '                raw = fp.read()',
    '            zi = zipfile.ZipInfo(filename=arc, date_time=(2026, 12, 22, 12, 0, 0))',
    '            zi.create_system = 0',
    '            zi.create_version = 20',
    '            zi.extract_version = 20',
    '            zi.external_attr = 0x20',
    '            zi.compress_type = zipfile.ZIP_DEFLATED',
    '            zf.writestr(zi, raw)',
    'sys.stdout.buffer.write(buf.getvalue())',
  ].join('\n');

  execFile(
    'python3',
    ['-c', pyScript, PACKAGE_DIR],
    { encoding: 'buffer', maxBuffer: 64 * 1024 * 1024 },
    (err, stdout) => {
      if (err || !stdout || stdout.length < 22 || stdout[0] !== 0x50 || stdout[1] !== 0x4b) {
        const staticZip = path.resolve(PROJECT_ROOT, 'public', 'NeuralBooster-Source-et-BuildCloud.zip');
        if (fs.existsSync(staticZip)) {
          const buf = fs.readFileSync(staticZip);
          res.status(200);
          res.setHeader('Content-Type', 'application/zip');
          res.setHeader('Content-Disposition', 'attachment; filename="NeuralBooster-Source-et-BuildCloud.zip"');
          res.setHeader('Content-Length', String(buf.length));
          res.setHeader('Cache-Control', 'no-store, no-transform');
          res.setHeader('X-Content-Type-Options', 'nosniff');
          res.end(buf);
          return;
        }
        res.status(500).json({ error: "Impossible de generer l'archive ZIP." });
        return;
      }
      res.status(200);
      res.setHeader('Content-Type', 'application/zip');
      res.setHeader('Content-Disposition', 'attachment; filename="NeuralBooster-Source-et-BuildCloud.zip"');
      res.setHeader('Content-Length', String(stdout.length));
      res.setHeader('Cache-Control', 'no-store, no-transform');
      res.setHeader('X-Content-Type-Options', 'nosniff');
      res.end(stdout);
    }
  );
});

async function startServer() {
  const staticZipPath = path.resolve(PROJECT_ROOT, 'public', 'NeuralBooster-Source-et-BuildCloud.zip');
  app.get('/NeuralBooster-Source-et-BuildCloud.zip', (_req, res, next) => {
    const prodZipPath = path.resolve(__dirname, 'dist', 'NeuralBooster-Source-et-BuildCloud.zip');
    const target = fs.existsSync(staticZipPath) ? staticZipPath : prodZipPath;
    if (!fs.existsSync(target)) {
      next();
      return;
    }
    const buf = fs.readFileSync(target);
    res.status(200);
    res.setHeader('Content-Type', 'application/zip');
    res.setHeader('Content-Disposition', 'attachment; filename="NeuralBooster-Source-et-BuildCloud.zip"');
    res.setHeader('Content-Length', String(buf.length));
    res.setHeader('Cache-Control', 'no-store, no-transform');
    res.setHeader('X-Content-Type-Options', 'nosniff');
    res.end(buf);
  });

  const isProd = process.env.NODE_ENV === 'production';
  if (!isProd) {
    const { createServer: createViteServer } = await import('vite');
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: 'spa',
    });
    app.use(vite.middlewares);
  } else {
    const distDir = path.resolve(__dirname, 'dist');
    app.use(
      express.static(distDir, {
        setHeaders: (res, filePath) => {
          if (filePath.toLowerCase().endsWith('.zip')) {
            res.setHeader('Content-Type', 'application/zip');
            res.setHeader('Content-Disposition', 'attachment; filename="NeuralBooster-Source-et-BuildCloud.zip"');
            res.setHeader('Cache-Control', 'no-store, no-transform');
            res.setHeader('X-Content-Type-Options', 'nosniff');
          }
        },
      })
    );
    app.get('*', (_req, res) => {
      res.sendFile(path.join(distDir, 'index.html'));
    });
  }

  app.listen(PORT, '0.0.0.0', () => {
    console.log(`NeuralBooster Download Portal ready on http://localhost:${PORT}`);
  });
}

startServer().catch((err) => {
  console.error('Failed to start server:', err);
  process.exit(1);
});
