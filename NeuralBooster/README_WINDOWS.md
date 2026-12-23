# NeuralBooster — Guide Windows x64 (ZERO installation sur votre PC)

## Méthode 1 — 100 % navigateur (la plus rapide, 0 Mo sur votre disque)

1. Depuis AI Studio, cliquez sur le bouton **GitHub** pour envoyer ce projet vers un dépôt GitHub.
2. Ouvrez l'onglet **Actions** de ce dépôt sur GitHub : le workflow `.github/workflows/build-windows.yml` compile automatiquement **`NeuralBoosterLauncher.exe`** et **`NeuralBoosterHook.dll`** sur Windows 2022 + CUDA 12.6.
3. Téléchargez **`NeuralBooster-Windows-x64.zip`** dans **Artifacts**, extrayez-le et lancez **`NeuralBoosterLauncher.exe`**.

## Méthode 2 — Script automatique sans rien installer (`COMPILATION_CLOUD_SANS_VS.bat`)

**Ne lancez pas `build.bat`** (réservé à Visual Studio local).

Double-cliquez sur **`COMPILATION_CLOUD_SANS_VS.bat`** :
- N'installe **ni Visual Studio, ni Git, ni GitHub CLI, ni CMake, ni CUDA** (0 Mo sur votre disque).
- Utilise uniquement **PowerShell** déjà intégré à Windows et l'API HTTPS de GitHub.
- Vous demande uniquement un jeton GitHub temporaire (`repo` + `workflow`, jamais sauvegardé sur votre PC).
- Crée le dépôt, envoie les fichiers en un seul commit, attend la compilation cloud, puis télécharge et extrait **`NeuralBoosterLauncher.exe`** et **`NeuralBoosterHook.dll`** dans **`Pret_a_Lancer\`**.

## Lancement en jeu

1. Ouvrez le dossier `Pret_a_Lancer\`.
2. Lancez **`NeuralBoosterLauncher.exe`** (en administrateur si le jeu l'exige) et sélectionnez votre jeu.
3. En jeu, appuyez sur **`INSERT`** ou **`F8`** pour ouvrir/fermer le menu Dear ImGui.

*Fichiers optionnels à déposer à côté de `NeuralBoosterHook.dll` : `models\neural_rt_fp16.engine` et `textures_ntc\`. `profiles\default.ini` est déjà inclus.*
