---
description: "Download and install alphashape on macOS, Windows or Linux, and verify the download with its checksum."
---

# Install

Every release publishes one package per platform on the
[releases page](https://github.com/aniketpratapsingh/alphashape/releases/latest). Each file
exists twice: under a versioned name (for example `alphashape-v0.9.0-macos-arm64.dmg`) and under
a version-less name that always points at the newest release.

| Platform | File | What it installs |
|---|---|---|
| macOS, Apple silicon | `alphashape-macos-arm64.dmg` | `alphashape.app` with the app, the command line and the Python module inside it |
| Windows 10/11, x86-64 | `alphashape-windows-x86_64.exe` | the app, the command line and the Python module |
| Ubuntu 24.04, x86-64 | `alphashape-linux-amd64.deb` | the app, the command line and the Python module for the system `python3` |
| Linux, any distribution, x86-64 | `alphashape-linux-x86_64.AppImage` | the app and the command line, with every non-glibc dependency bundled (no Python module) |

A release also carries `alphashape-<version>-linux-x86_64.tar.gz` and
`alphashape-<version>-windows-x86_64.zip` archives, plus `SHA256SUMS`, `NOTICE.txt`,
`sbom.spdx.json` and `provenance.sigstore.json` (the Sigstore bundle of the installers' build
provenance; verify with `gh attestation verify <file> --bundle provenance.sigstore.json --repo aniketpratapsingh/alphashape`).

## Verify the download

`SHA256SUMS` lists every platform's files, so check only the one you downloaded:

=== "Linux"

    ```sh
    sha256sum --ignore-missing -c SHA256SUMS
    ```

=== "macOS"

    ```sh
    grep 'macos-arm64' SHA256SUMS | shasum -a 256 -c -
    ```

=== "Windows (PowerShell)"

    ```powershell
    $file = Get-ChildItem .\alphashape-*-windows-x86_64.exe
    $actual = (Get-FileHash $file -Algorithm SHA256).Hash.ToLower()
    $expected = (Select-String -Path .\SHA256SUMS -Pattern 'windows-x86_64\.exe').Line.Split()[0]
    if ($actual -eq $expected) { "OK" } else { "MISMATCH" }
    ```

## macOS

1. Open the `.dmg` and drag **alphashape** into **Applications**.
2. The app is ad-hoc signed and not notarized, so the first launch is blocked. macOS 15
   removed the right-click **Open** shortcut. Try to open the app once, then go to
   **System Settings → Privacy & Security** and choose **Open Anyway**.
3. Alternatively, clear the quarantine flag once from a terminal:

    ```sh
    xattr -dr com.apple.quarantine /Applications/alphashape.app
    ```

The command-line tool is inside the bundle at
`/Applications/alphashape.app/Contents/MacOS/alphashape-cli`. Add that directory to your `PATH`
or call the full path. The Python module is in the bundle's resources:

```sh
PYTHONPATH=/Applications/alphashape.app/Contents/Resources/python python3 -c "import alphashape"
```

The module is built for one CPython minor version; its file name says which, for example
`alphashape.cpython-313-darwin.so`.

## Windows

1. Run the installer. Windows Defender SmartScreen shows **Windows protected your PC**,
   because the installer has no Authenticode signature.
2. Choose **More info**, check that the app is **alphashape**, then choose **Run anyway**.
   Verifying the download against `SHA256SUMS` (above) is the way to confirm it is the file
   the project published.

By default the installer installs for the current user into
`%LOCALAPPDATA%\Programs\alphashape`. A per-machine install goes to
`%ProgramFiles%\alphashape`. The command-line folder is **not** added to `PATH` unless you tick
the optional **Add to PATH** entry on the components page. Without it, call
`%LOCALAPPDATA%\Programs\alphashape\bin\alphashape-cli.exe`. The Python module needs
`PYTHONPATH=%LOCALAPPDATA%\Programs\alphashape\python` (and `%ProgramFiles%\alphashape\python`
for a per-machine install).

A machine with no Vulkan driver still runs the app: the GPU layer reports why it is unavailable
and every task falls back to the CPU.

## Linux

=== "Ubuntu 24.04 (.deb)"

    ```sh
    sudo apt install ./alphashape-linux-amd64.deb
    ```

    `alphashape-gui` and `alphashape-cli` go to `/usr/bin`, and the Python module to
    `/usr/lib/python3/dist-packages`.

=== "AppImage"

    ```sh
    chmod +x alphashape-linux-x86_64.AppImage
    ./alphashape-linux-x86_64.AppImage
    ```

    The command line runs through the same file when `cli` is the first argument:

    ```sh
    ./alphashape-linux-x86_64.AppImage cli --list-tasks
    ```

## Check the installation

```sh
alphashape-cli --version
alphashape-cli --gpu-info     # lists the Vulkan devices; exits 1 with the reason when none is usable
alphashape-cli --proj-info    # names the PROJ database the engine found
```

Use the full path to `alphashape-cli` where the table above says it is not on `PATH`.

## Updates

The app can check GitHub for a newer release (once at startup, at most every 24 hours, and on
**Help → Check for Updates...**). It installs nothing until you ask, and verifies the download
against the release's `SHA256SUMS` first. Preferences (**Edit → Preferences**) hold the switch
and the release channel. Set `ALPHASHAPE_NO_UPDATE_CHECK=1`, or start the app with
`--no-update-check`, to disable every request. The only traffic is a request to the public
GitHub Releases API and, after you approve a download, the file and its checksums; no usage data
is sent.

## Building from source

See the
[README](https://github.com/aniketpratapsingh/alphashape/blob/main/README.md#building-from-source)
for the requirements and commands.

## Starting the app from a terminal

`alphashape-gui` accepts a few options (`alphashape-gui --help` prints them):

| Option | Effect |
|---|---|
| `[project]` or `--open <path>` | open a project |
| `--new [path]` | start with an empty project, optionally to be saved at `path` |
| `--theme dark\|light` | use this theme for the session |
| `--reset-settings` | discard stored settings before starting |
| `--no-update-check` | never contact GitHub |
| `--log-level <level>` | `trace`, `debug`, `info`, `warn`, `error` or `off` (default `info`) |
| `-r`, `--run-script <file.py>` | run a Python script and exit without a window; with `--gui` the window opens and the script runs in its console |
| `--version`, `--help` | print the version or the usage text |
