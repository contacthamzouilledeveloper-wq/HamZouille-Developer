import React, { useEffect, useMemo, useState } from 'react';
import {
  Check,
  Copy,
  Download,
  FileCode2,
  FolderArchive,
  Search,
  Terminal,
  X,
} from 'lucide-react';

interface PackageFileEntry {
  path: string;
  name: string;
  module: string;
  sizeBytes: number;
  ext: string;
}

interface ModuleSummary {
  name: string;
  fileCount: number;
  sizeBytes: number;
}

interface PackageMetadata {
  packageName: string;
  archiveFilename: string;
  fileCount: number;
  totalBytes: number;
  hasCloudWorkflow: boolean;
  serverPlatform: string;
  canCompileWindowsHere: boolean;
  modules: ModuleSummary[];
  files: PackageFileEntry[];
}

interface LoadedFile {
  path: string;
  name: string;
  sizeBytes: number;
  content: string;
}

function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} o`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} Ko`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} Mo`;
}

export default function App() {
  const [pkg, setPkg] = useState<PackageMetadata | null>(null);
  const [loadingPkg, setLoadingPkg] = useState(true);
  const [pkgError, setPkgError] = useState<string | null>(null);

  const [selectedModule, setSelectedModule] = useState<string>('Tous');
  const [searchQuery, setSearchQuery] = useState('');
  const [activeFile, setActiveFile] = useState<LoadedFile | null>(null);
  const [loadingFile, setLoadingFile] = useState(false);
  const [fileError, setFileError] = useState<string | null>(null);

  const [copiedCmd, setCopiedCmd] = useState(false);
  const [downloadingZip, setDownloadingZip] = useState(false);
  const [zipStatus, setZipStatus] = useState<{ kind: 'ok' | 'err'; text: string } | null>(null);

  useEffect(() => {
    let cancelled = false;
    setLoadingPkg(true);
    fetch('/api/package')
      .then(async (res) => {
        if (!res.ok) throw new Error('Erreur lors du chargement du catalogue.');
        return (await res.json()) as PackageMetadata;
      })
      .then((data) => {
        if (!cancelled) {
          setPkg(data);
          setPkgError(null);
        }
      })
      .catch((err: unknown) => {
        if (!cancelled) {
          setPkgError(err instanceof Error ? err.message : 'Erreur réseau.');
        }
      })
      .finally(() => {
        if (!cancelled) setLoadingPkg(false);
      });
    return () => {
      cancelled = true;
    };
  }, []);

  const filteredFiles = useMemo(() => {
    if (!pkg) return [];
    const q = searchQuery.trim().toLowerCase();
    return pkg.files.filter((file) => {
      const matchModule = selectedModule === 'Tous' || file.module === selectedModule;
      if (!matchModule) return false;
      if (!q) return true;
      return (
        file.path.toLowerCase().includes(q) ||
        file.module.toLowerCase().includes(q)
      );
    });
  }, [pkg, selectedModule, searchQuery]);

  const moduleTabs = useMemo(() => {
    if (!pkg) return ['Tous'];
    return ['Tous', ...pkg.modules.map((m) => m.name)];
  }, [pkg]);

  async function fetchVerifiedZip(url: string): Promise<ArrayBuffer> {
    const res = await fetch(url, { cache: 'no-store' });
    if (!res.ok) {
      throw new Error(`HTTP ${res.status}`);
    }
    const buf = await res.arrayBuffer();
    const view = new Uint8Array(buf);
    const isPkZip =
      view.length >= 22 &&
      view[0] === 0x50 &&
      view[1] === 0x4b &&
      view[2] === 0x03 &&
      view[3] === 0x04;
    if (!isPkZip) {
      throw new Error("La réponse reçue n'est pas une archive ZIP valide (signature PK absente).");
    }
    return buf;
  }

  async function handleDownloadZip() {
    setDownloadingZip(true);
    setZipStatus(null);
    const filename = pkg?.archiveFilename ?? 'NeuralBooster-Source-et-BuildCloud.zip';
    try {
      let buf: ArrayBuffer;
      try {
        buf = await fetchVerifiedZip('/api/download/zip');
      } catch {
        buf = await fetchVerifiedZip('/NeuralBooster-Source-et-BuildCloud.zip');
      }

      const blob = new Blob([buf], { type: 'application/zip' });
      const blobUrl = URL.createObjectURL(blob);
      const link = document.createElement('a');
      link.href = blobUrl;
      link.download = filename;
      document.body.appendChild(link);
      link.click();
      link.remove();
      window.setTimeout(() => URL.revokeObjectURL(blobUrl), 10000);
      setZipStatus({
        kind: 'ok',
        text: `Archive ZIP vérifiée (${formatBytes(buf.byteLength)} · signature PK OK).`,
      });
    } catch (err: unknown) {
      setZipStatus({
        kind: 'err',
        text:
          err instanceof Error
            ? `Échec du téléchargement : ${err.message}. Utilisez le lien direct ci-dessous.`
            : 'Échec du téléchargement. Utilisez le lien direct ci-dessous.',
      });
    } finally {
      setDownloadingZip(false);
    }
  }

  function handleDownloadWorkflow() {
    const link = document.createElement('a');
    link.href = '/api/download/workflow';
    link.download = 'build-windows.yml';
    document.body.appendChild(link);
    link.click();
    link.remove();
  }

  async function handleInspectFile(filePath: string) {
    setLoadingFile(true);
    setFileError(null);
    try {
      const res = await fetch(`/api/file?path=${encodeURIComponent(filePath)}`);
      if (!res.ok) throw new Error('Impossible de lire ce fichier.');
      const data = (await res.json()) as LoadedFile;
      setActiveFile(data);
    } catch (err: unknown) {
      setFileError(err instanceof Error ? err.message : 'Erreur de lecture.');
    } finally {
      setLoadingFile(false);
    }
  }

  function handleCopyTagCommand() {
    const cmd = 'git init && git add . && git commit -m "NeuralBooster v1.0" && git tag v1.0.0 && git push -u origin main --tags';
    navigator.clipboard?.writeText(cmd).then(() => {
      setCopiedCmd(true);
      window.setTimeout(() => setCopiedCmd(false), 1800);
    }).catch(() => {
      setCopiedCmd(false);
    });
  }

  return (
    <div className="min-h-screen bg-[#0B1120] text-slate-100">
      {/* Top Bar — strictly 3 zones */}
      <header className="sticky top-0 z-30 border-b border-slate-800/80 bg-[#0B1120]/95 backdrop-blur-sm">
        <div className="mx-auto flex max-w-6xl items-center justify-between gap-8 px-6 py-4">
          <a
            href="#telecharger"
            className="text-base font-bold tracking-tight text-white whitespace-nowrap shrink-0"
          >
            NeuralBooster
          </a>

          <nav className="hidden md:flex items-center gap-6 text-sm font-medium text-slate-300">
            <a href="#telecharger" className="hover:text-white transition-colors whitespace-nowrap shrink-0">
              Télécharger
            </a>
            <a href="#cloud-build" className="hover:text-white transition-colors whitespace-nowrap shrink-0">
              Build Cloud
            </a>
            <a href="#fichiers" className="hover:text-white transition-colors whitespace-nowrap shrink-0">
              Fichiers
            </a>
            <a href="#lancement" className="hover:text-white transition-colors whitespace-nowrap shrink-0">
              Lancement
            </a>
          </nav>

          <button
            type="button"
            onClick={handleDownloadZip}
            className="inline-flex items-center gap-2 rounded-md bg-blue-600 px-4 py-2 text-sm font-medium text-white hover:bg-blue-500 transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-blue-400 whitespace-nowrap shrink-0 cursor-pointer"
          >
            <Download className="h-4 w-4 shrink-0" aria-hidden="true" />
            <span>{downloadingZip ? 'Préparation…' : 'Télécharger .zip'}</span>
          </button>
        </div>
      </header>

      <main className="mx-auto max-w-6xl px-6 pb-20">
        {/* Hero / Primary Download Anchor */}
        <section id="telecharger" className="border-b border-slate-800/80 py-14">
          <div className="max-w-3xl">
            <h1 className="text-3xl sm:text-4xl font-bold tracking-tight text-white [text-wrap:balance]">
              Téléchargez le pack complet NeuralBooster et compilez sans Visual Studio
            </h1>
            <p className="mt-4 text-base leading-relaxed text-slate-300 max-w-2xl">
              Ce serveur fonctionne sous Linux sans MSVC, DirectX SDK ni CUDA Toolkit : il est donc
              techniquement impossible d&apos;y produire un faux fichier <code className="font-mono text-slate-100">.exe</code>.
              À la place, vous téléchargez ici la vraie archive complète contenant les 5 modules natifs
              Windows ainsi que le workflow cloud <strong>GitHub Actions</strong> qui compile
              automatiquement <code className="font-mono text-slate-100">NeuralBoosterLauncher.exe</code> et{' '}
              <code className="font-mono text-slate-100">NeuralBoosterHook.dll</code> sans installer Visual Studio sur votre PC.
            </p>

            <div className="mt-8 flex flex-wrap items-center gap-4">
              <button
                type="button"
                onClick={handleDownloadZip}
                className="inline-flex items-center gap-2.5 rounded-md bg-blue-600 px-5 py-3 text-sm font-semibold text-white hover:bg-blue-500 transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-blue-400 whitespace-nowrap shrink-0 cursor-pointer"
              >
                <FolderArchive className="h-4 w-4 shrink-0" aria-hidden="true" />
                <span>Télécharger NeuralBooster.zip</span>
              </button>

              <button
                type="button"
                onClick={handleDownloadWorkflow}
                className="inline-flex items-center gap-2 rounded-md border border-slate-700 bg-slate-900 px-4 py-3 text-sm font-medium text-slate-200 hover:bg-slate-800 hover:text-white transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-slate-500 whitespace-nowrap shrink-0 cursor-pointer"
              >
                <Download className="h-4 w-4 shrink-0" aria-hidden="true" />
                <span>Workflow build-windows.yml</span>
              </button>

              <a
                href="/NeuralBooster-Source-et-BuildCloud.zip"
                download="NeuralBooster-Source-et-BuildCloud.zip"
                className="text-sm font-medium text-blue-400 underline-offset-4 hover:text-blue-300 hover:underline whitespace-nowrap shrink-0"
              >
                Lien direct .zip
              </a>
            </div>

            {zipStatus && (
              <p
                role="status"
                className={`mt-4 text-xs font-mono ${
                  zipStatus.kind === 'ok' ? 'text-emerald-400' : 'text-red-400'
                }`}
              >
                {zipStatus.text}
              </p>
            )}

            <div className="mt-6 flex flex-wrap items-center gap-x-3 gap-y-1 text-xs text-slate-400 font-mono tabular-nums">
              {loadingPkg && <span>Lecture du package en cours…</span>}
              {pkgError && <span className="text-red-400">{pkgError}</span>}
              {pkg && (
                <>
                  <span>{pkg.fileCount} fichiers réels</span>
                  <span aria-hidden="true">·</span>
                  <span>{formatBytes(pkg.totalBytes)} non compressés</span>
                  <span aria-hidden="true">·</span>
                  <span>Windows 10/11 x64</span>
                  <span aria-hidden="true">·</span>
                  <span>C++20 / CUDA / HLSL / Python</span>
                </>
              )}
            </div>
          </div>

          {/* Flat 4-column summary row */}
          <div className="mt-12 grid grid-cols-1 gap-6 border-t border-slate-800/80 pt-8 sm:grid-cols-2 lg:grid-cols-4">
            <div>
              <p className="text-sm font-semibold text-white">Exécutable lanceur</p>
              <p className="mt-1 text-xs leading-relaxed text-slate-400">
                <span className="font-mono text-slate-300">NeuralBoosterLauncher.exe</span> — sélection du jeu et injection propre de la DLL.
              </p>
            </div>
            <div>
              <p className="text-sm font-semibold text-white">Moteur graphique</p>
              <p className="mt-1 text-xs leading-relaxed text-slate-400">
                <span className="font-mono text-slate-300">NeuralBoosterHook.dll</span> — hooks DX11/DX12, CUDA zéro-copie, NTC et TensorRT.
              </p>
            </div>
            <div>
              <p className="text-sm font-semibold text-white">Optical Flow &amp; Overlay</p>
              <p className="mt-1 text-xs leading-relaxed text-slate-400">
                Interpolation x2, netteté RCAS et menu Dear ImGui activable avec <span className="font-mono text-slate-300">INSERT</span> ou <span className="font-mono text-slate-300">F8</span>.
              </p>
            </div>
            <div>
              <p className="text-sm font-semibold text-white">Compilation cloud incluse</p>
              <p className="mt-1 text-xs leading-relaxed text-slate-400">
                <span className="font-mono text-slate-300">build-windows.yml</span> compile le tout sur <span className="font-mono text-slate-300">windows-2022</span> sans Visual Studio local.
              </p>
            </div>
          </div>
        </section>

        {/* Cloud Build Steps — Zero Visual Studio */}
        <section id="cloud-build" className="border-b border-slate-800/80 py-14">
          <div className="max-w-2xl">
            <h2 className="text-2xl font-bold tracking-tight text-white">
              Obtenir le .exe prêt à lancer sans Visual Studio
            </h2>
            <p className="mt-2 text-sm leading-relaxed text-slate-400">
              GitHub fournit gratuitement une machine virtuelle Windows 2022 dans le cloud pour les dépôts publics
              avec MSVC, CMake et CUDA déjà utilisables via le fichier inclus dans l&apos;archive.
            </p>
          </div>

          <div className="mt-8 grid grid-cols-1 gap-8 md:grid-cols-3">
            <div className="border-t border-slate-700 pt-5">
              <p className="text-xs font-mono text-slate-400">01. Archive</p>
              <h3 className="mt-2 text-base font-semibold text-white">Téléchargez le ZIP</h3>
              <p className="mt-2 text-sm leading-relaxed text-slate-400">
                Extrayez <span className="font-mono text-slate-300">NeuralBooster/</span> sur votre ordinateur.
                Il contient déjà <span className="font-mono text-slate-300">.github/workflows/build-windows.yml</span> et <span className="font-mono text-slate-300">profiles/default.ini</span>.
              </p>
            </div>

            <div className="border-t border-slate-700 pt-5">
              <p className="text-xs font-mono text-slate-400">02. Zéro installation</p>
              <h3 className="mt-2 text-base font-semibold text-white">Lancez COMPILATION_CLOUD_SANS_VS.bat</h3>
              <p className="mt-2 text-sm leading-relaxed text-slate-400">
                N&apos;installe <strong>ni Visual Studio, ni Git, ni GitHub CLI</strong>. Utilise uniquement PowerShell intégré à Windows
                pour envoyer le dossier via l&apos;API GitHub et lancer la compilation CUDA 12.6 dans le cloud.
              </p>
            </div>

            <div className="border-t border-slate-700 pt-5">
              <p className="text-xs font-mono text-slate-400">03. Prêt à jouer</p>
              <h3 className="mt-2 text-base font-semibold text-white">Dossier Pret_a_Lancer\</h3>
              <p className="mt-2 text-sm leading-relaxed text-slate-400">
                Le script télécharge et extrait automatiquement <span className="font-mono text-slate-300">NeuralBoosterLauncher.exe</span> et{' '}
                <span className="font-mono text-slate-300">NeuralBoosterHook.dll</span> dans <span className="font-mono text-slate-300">Pret_a_Lancer\</span>.
                Il ne reste qu&apos;à lancer le jeu.
              </p>
            </div>
          </div>

          <div className="mt-8 flex flex-col gap-3 rounded-lg border border-slate-800 bg-[#0F172A] p-4 sm:flex-row sm:items-center sm:justify-between">
            <div className="flex min-w-0 items-center gap-3">
              <Terminal className="h-4 w-4 shrink-0 text-slate-400" aria-hidden="true" />
              <code className="truncate font-mono text-xs text-slate-200">
                git init &amp;&amp; git add . &amp;&amp; git commit -m &quot;NeuralBooster v1.0&quot; &amp;&amp; git tag v1.0.0 &amp;&amp; git push -u origin main --tags
              </code>
            </div>
            <button
              type="button"
              onClick={handleCopyTagCommand}
              className="inline-flex items-center justify-center gap-2 rounded-md border border-slate-700 bg-slate-900 px-3 py-2 text-xs font-medium text-slate-200 hover:bg-slate-800 transition-colors whitespace-nowrap shrink-0 cursor-pointer"
            >
              {copiedCmd ? (
                <>
                  <Check className="h-3.5 w-3.5 text-emerald-400" aria-hidden="true" />
                  <span>Copié</span>
                </>
              ) : (
                <>
                  <Copy className="h-3.5 w-3.5" aria-hidden="true" />
                  <span>Copier la commande</span>
                </>
              )}
            </button>
          </div>
        </section>

        {/* Real File Browser & Source Inspector */}
        <section id="fichiers" className="border-b border-slate-800/80 py-14">
          <div className="flex flex-col gap-4 sm:flex-row sm:items-end sm:justify-between">
            <div>
              <h2 className="text-2xl font-bold tracking-tight text-white">Contenu réel de l&apos;archive</h2>
              <p className="mt-1 text-sm text-slate-400">
                Inspectez ou téléchargez individuellement chaque fichier source présent dans <span className="font-mono text-slate-300">NeuralBooster/</span>.
              </p>
            </div>

            <div className="relative w-full sm:w-72">
              <Search
                className="pointer-events-none absolute left-3 top-1/2 h-4 w-4 -translate-y-1/2 text-slate-500"
                aria-hidden="true"
              />
              <input
                type="search"
                value={searchQuery}
                onChange={(e) => setSearchQuery(e.target.value)}
                placeholder="Filtrer un fichier…"
                aria-label="Filtrer un fichier"
                className="w-full rounded-md border border-slate-700 bg-[#0F172A] py-2 pl-9 pr-3 text-sm text-slate-100 placeholder:text-slate-500 focus:border-blue-500 focus:outline-none focus:ring-1 focus:ring-blue-500"
              />
            </div>
          </div>

          {/* Interactive Module Filter Buttons */}
          <div className="mt-6 flex flex-wrap gap-1.5">
            {moduleTabs.map((mod) => {
              const active = selectedModule === mod;
              return (
                <button
                  key={mod}
                  type="button"
                  onClick={() => setSelectedModule(mod)}
                  className={`rounded-md px-3 py-1.5 text-xs font-medium transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                    active
                      ? 'bg-blue-600 text-white'
                      : 'bg-slate-900 text-slate-300 hover:bg-slate-800 hover:text-white border border-slate-800'
                  }`}
                >
                  {mod}
                </button>
              );
            })}
          </div>

          {/* High-Density Data Table */}
          <div className="mt-6 overflow-hidden rounded-lg border border-slate-800 bg-[#0F172A]">
            <div className="overflow-x-auto">
              <table className="w-full border-collapse text-left text-sm">
                <thead>
                  <tr className="border-b border-slate-800 text-xs font-medium text-slate-400">
                    <th className="px-4 py-3">Fichier</th>
                    <th className="px-4 py-3">Module</th>
                    <th className="px-4 py-3 text-right">Taille</th>
                    <th className="px-4 py-3 text-right">Action</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-800/70">
                  {loadingPkg && (
                    <tr>
                      <td colSpan={4} className="px-4 py-8 text-center text-sm text-slate-400">
                        Chargement de la liste des fichiers…
                      </td>
                    </tr>
                  )}
                  {!loadingPkg && filteredFiles.length === 0 && (
                    <tr>
                      <td colSpan={4} className="px-4 py-8 text-center text-sm text-slate-400">
                        Aucun fichier ne correspond à votre filtre.
                      </td>
                    </tr>
                  )}
                  {filteredFiles.map((file) => (
                    <tr
                      key={file.path}
                      className="hover:bg-slate-800/40 transition-colors"
                    >
                      <td className="px-4 py-2.5">
                        <button
                          type="button"
                          onClick={() => handleInspectFile(file.path)}
                          className="inline-flex items-center gap-2 text-left font-mono text-xs text-slate-100 hover:text-blue-400 transition-colors cursor-pointer"
                        >
                          <FileCode2 className="h-3.5 w-3.5 shrink-0 text-slate-500" aria-hidden="true" />
                          <span className="truncate max-w-md">{file.path}</span>
                        </button>
                      </td>
                      <td className="px-4 py-2.5 text-xs text-slate-400 whitespace-nowrap">
                        {file.module}
                      </td>
                      <td className="px-4 py-2.5 text-right font-mono text-xs text-slate-400 tabular-nums whitespace-nowrap">
                        {formatBytes(file.sizeBytes)}
                      </td>
                      <td className="px-4 py-2.5 text-right whitespace-nowrap">
                        <a
                          href={`/api/file?path=${encodeURIComponent(file.path)}&download=1`}
                          download={file.name}
                          className="text-xs font-medium text-blue-400 hover:text-blue-300 transition-colors"
                        >
                          Télécharger
                        </a>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>

          {/* Inline File Viewer */}
          {(loadingFile || fileError || activeFile) && (
            <div className="mt-6 rounded-lg border border-slate-800 bg-[#0F172A]">
              <div className="flex items-center justify-between gap-4 border-b border-slate-800 px-4 py-3">
                <div className="min-w-0">
                  <p className="truncate font-mono text-xs font-medium text-white">
                    {activeFile ? activeFile.path : 'Chargement…'}
                  </p>
                  {activeFile && (
                    <p className="mt-0.5 font-mono text-[11px] text-slate-400 tabular-nums">
                      {formatBytes(activeFile.sizeBytes)}
                    </p>
                  )}
                </div>
                <div className="flex items-center gap-2 shrink-0">
                  {activeFile && (
                    <a
                      href={`/api/file?path=${encodeURIComponent(activeFile.path)}&download=1`}
                      download={activeFile.name}
                      className="inline-flex items-center gap-1.5 rounded-md border border-slate-700 px-3 py-1.5 text-xs font-medium text-slate-200 hover:bg-slate-800 transition-colors"
                    >
                      <Download className="h-3.5 w-3.5" aria-hidden="true" />
                      <span>Télécharger</span>
                    </a>
                  )}
                  <button
                    type="button"
                    onClick={() => {
                      setActiveFile(null);
                      setFileError(null);
                    }}
                    aria-label="Fermer l'aperçu"
                    className="rounded-md p-1.5 text-slate-400 hover:bg-slate-800 hover:text-white transition-colors cursor-pointer"
                  >
                    <X className="h-4 w-4" aria-hidden="true" />
                  </button>
                </div>
              </div>

              {loadingFile && (
                <div className="px-4 py-8 text-center text-sm text-slate-400">
                  Lecture du fichier…
                </div>
              )}
              {fileError && (
                <div className="px-4 py-6 text-sm text-red-400">{fileError}</div>
              )}
              {activeFile && !loadingFile && (
                <pre className="max-h-[420px] overflow-auto p-4 font-mono text-xs leading-relaxed text-slate-200">
                  <code>{activeFile.content}</code>
                </pre>
              )}
            </div>
          )}
        </section>

        {/* Runtime Requirements & Local Folder Layout */}
        <section id="lancement" className="pt-14">
          <div className="grid grid-cols-1 gap-10 md:grid-cols-2">
            <div>
              <h2 className="text-xl font-bold tracking-tight text-white">
                Prérequis sur votre PC pour exécuter le logiciel
              </h2>
              <ul className="mt-4 space-y-2.5 text-sm text-slate-300">
                <li>Windows 10 ou Windows 11 (64 bits uniquement).</li>
                <li>Carte graphique NVIDIA RTX (Turing 75, Ampere 86 ou Ada 89) avec pilote récent.</li>
                <li>Aucun besoin de Visual Studio si vous utilisez le build cloud GitHub Actions.</li>
                <li>
                  TensorRT reste optionnel : pour activer l&apos;inférence neuronale du Module 3, fournissez{' '}
                  <code className="font-mono text-slate-100">models/neural_rt_fp16.engine</code> et compilez avec{' '}
                  <code className="font-mono text-slate-100">TENSORRT_ROOT</code>.
                </li>
              </ul>
            </div>

            <div>
              <h2 className="text-xl font-bold tracking-tight text-white">
                Structure finale prête à lancer
              </h2>
              <pre className="mt-4 overflow-x-auto rounded-lg border border-slate-800 bg-[#0F172A] p-4 font-mono text-xs leading-relaxed text-slate-300">
{`NeuralBooster-Windows-x64/
├── NeuralBoosterLauncher.exe
├── NeuralBoosterHook.dll
├── NeuralNtcTool.exe
├── NeuralTrtBuilder.exe
├── profiles/
│   └── default.ini
├── models/          (neural_rt_fp16.engine optionnel)
├── textures_ntc/    (packs .nbtc optionnels)
└── logs/`}
              </pre>
            </div>
          </div>
        </section>
      </main>

      <footer className="border-t border-slate-800/80 py-6">
        <div className="mx-auto flex max-w-6xl flex-col gap-2 px-6 text-xs text-slate-500 sm:flex-row sm:items-center sm:justify-between">
          <span>NeuralBooster · Package source complet &amp; pipeline CI Windows</span>
          <span>Raccourci overlay en jeu : INSERT ou F8</span>
        </div>
      </footer>
    </div>
  );
}
