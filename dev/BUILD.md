# Building Warp for Windows

Run these commands in PowerShell from the root of a clean checkout. Use 64-bit CPython 3.12 and the .NET Framework 4.8 C# compiler at `%WINDIR%\Microsoft.NET\Framework64\v4.0.30319\csc.exe`. Packaging uses the Python standard library. Running the full application also requires an OpenGL 4.3 driver and a supported NVIDIA GPU.

## Compile

```powershell
py -3.12 -B pack.py
```

The first build downloads the Windows embeddable Python archive from python.org and checks its size and SHA-256 against the [dependency lock](runtime.lock.json). Later builds can reuse the verified copy in `build/packages`. The builder compiles the x64 pose worker and launcher and embeds the app, interpreter, CUDA and OpenGL sources, segmentation weights and notices.

Outputs include `Release/Warp.exe`, `Release/Warp.exe.sha256`, the embedded ZIP at `build/components.zip` and the build record at `build/package.json`.

## Run

Double-click `Release/Warp.exe` and approve installation. The launcher obtains the remaining archives from the publishers, verifies the bytes, then installs the selected components into a private directory inside `Release/Warp Runtime`. A failed installation leaves no ready marker. Once installed, the runtime needs no further downloads for normal operation.

To prepare the runtime without opening the desktop, use the following PowerShell commands. The first run of `--prepare-runtime` authorizes the same downloads as the desktop prompt.

```powershell
$exe = (Resolve-Path -LiteralPath .\Release\Warp.exe).Path
$setup = Start-Process -FilePath $exe -ArgumentList '--prepare-runtime' -WindowStyle Hidden -Wait -PassThru
if ($setup.ExitCode -ne 0) { throw 'Runtime setup failed' }
$metadata = Get-Content -LiteralPath .\build\package.json -Raw | ConvertFrom-Json
$runtime = Join-Path .\Release $metadata.runtime
$python = Join-Path $runtime 'runtime\python.exe'
```

The launcher's runtime path includes a digest of the application payload. Rebuild with `py -3.12 -B pack.py` after editing the source. Changes to the payload produce a new runtime directory. Keep the `Projects`, `Settings` and `Automation` directories when moving a personal installation. Never publish these directories.

## Set up an offline PC

On an online machine, use a checkout that matches the version of the executable.

```powershell
py -3.12 -B pack.py --fetch --packages '.\Release\Warp packages'
```

Copy `Warp.exe` and the whole `Warp packages` folder together to a writable directory on the offline PC. When that folder is present, setup uses only those archives and fails if one is missing or fails its checksum. To return to normal download behavior, move the package folder elsewhere before starting setup. For a fully offline **build**, supply that same cache to `pack.py --offline --packages <folder>`.

The package cache includes third-party software under separate terms. It is intended for preparing your own installations. The [public release](https://github.com/HannsGrubers/Warp/releases) distributes the executable and checksum separately from those archives.

## Verify a build

Use the variables from the headless setup block above.

```powershell
py -3.12 -B qa/check_imports.py
py -3.12 -B dev/notices.py --check
& $python -B -m unittest discover -s qa -p 'test_*.py'
$check = Start-Process -FilePath $exe -ArgumentList '--check' -WindowStyle Hidden -Wait -PassThru
if ($check.ExitCode -ne 0) { throw 'Application diagnostics failed' }
Get-Content -LiteralPath .\Release\Diagnostics\check.json
```

The full suite exercises GPU paths. The hidden desktop diagnostics also check the native worker, COLMAP, Brush, CUDA kernels, viewport movement and PLY export. For camera tests without CUDA training, run `& $python -B .\qa\test_wide_lens.py`. The [MCP guide](../docs/MCP.md) covers a separate local job host and stdio client.

## Contributing

- [app](../app/) contains the desktop, job controller and importers. Start with [the architecture guide](../docs/Architecture.md).
- [app/solver](../app/solver/) contains camera estimation and the C# numerical worker. [app/warpspeed](../app/warpspeed/) contains the trainer and CUDA kernels.
- [assets](../assets/) contains shaders and interface artwork.
- [Launcher.cs](Launcher.cs), [runtime.py](runtime.py) and [pack.py](../pack.py) implement startup, package installation and release builds. Review upstream licenses and refresh the lock and notices when changing a dependency.

Optional developer tools live in a separate environment. Node.js is needed only for the offline source reader’s navigation checks.

```powershell
py -3.12 -m venv .venv
& .\.venv\Scripts\python.exe -m pip install -r dev/requirements.txt
& .\.venv\Scripts\ruff.exe check app dev qa pack.py
& .\.venv\Scripts\ruff.exe format --check app dev qa pack.py
& .\.venv\Scripts\python.exe -B dev/mcp/build_guide.py
& .\.venv\Scripts\python.exe -B dev/reader/build.py
& .\.venv\Scripts\python.exe -B dev/reader/build.py --check
```

Open `Read Warp.html` in the checkout to browse the generated source guide. It is rebuilt locally and excluded from Git.
