---
description: "Try alphashape on 18 real drone photographs with one click or one command, without finding a dataset first."
---

# Try the sample project

No photographs of your own yet? alphashape can fetch 18 real, geotagged drone photographs of a
beach and start a project with them. From the next release on, the photographs are published with every release, so the
sample matches the version you run.

Nothing is downloaded until you ask for it: the app and the command line contact GitHub only when
you choose the entries below.

!!! note "Availability"
    **Help → Try the Sample Project...** and `alphashape-cli --fetch-sample` are available from
    the **next release** onward; builds published before that do not have them. The photographs
    themselves are attached to every release from that one on, so you can always
    [download them by hand](#download-it-yourself) and use them with any version.

## Download it yourself

`alphashape-sample-brighton-beach.zip` is attached to every
[release](https://github.com/aniketpratapsingh/alphashape/releases/latest), and
`https://github.com/aniketpratapsingh/alphashape/releases/latest/download/alphashape-sample-brighton-beach.zip`
always fetches the newest stable release's copy. It is listed in the release's `SHA256SUMS`. Unpack it and use
**File → Add Photos** (or the `--new ... --add-images` command shown [below](#on-the-command-line)) on the files in its `images` folder.

## In the app

Choose **Help → Try the Sample Project...**, or press **Try the sample project...** on the start
screen. A window tells you what will happen and where the files will go (a folder of your choice,
by default alphashape's per-user data folder). Press **Download**:

1. the zip (about 70 MB) is downloaded from the release your version of alphashape was published
   with (a release candidate therefore finds its own sample), or from the newest release when that
   one does not exist, with a progress bar and a
   **Cancel** button;
2. it is checked against the `SHA256SUMS` of the release that served it, and discarded if it does not
   match;
3. the photographs are unpacked, a new project is created and the photographs are added.

Then choose **Workflow → Match Photos** and **Workflow → Align Cameras** and carry on with
[the first-project walk-through](first-project-gui.md). Aligning the 18 photographs (4000 × 2250
pixels) takes a few minutes on a laptop.

If you are offline, or no release carries the sample yet, the window says so and
offers **Try again**; nothing is kept from a failed attempt.

## On the command line

```sh
alphashape-cli --fetch-sample ~/alphashape-sample
```

This downloads, verifies and unpacks the sample into the folder, then prints the commands to run
next (on Windows the photographs are listed one by one, because `cmd` and PowerShell do not expand
`*`):

```sh
alphashape-cli --new brighton.psx --add-images ~/alphashape-sample/alphashape-sample-brighton-beach/images/*
alphashape-cli --project brighton.psx --task MatchPhotos
alphashape-cli --project brighton.psx --task AlignCameras
```

The rest of the pipeline is in [First project on the command line](first-project-cli.md).

## Credit and licence

The photographs are from the
[OpenDroneMap drone_dataset_brighton_beach](https://github.com/OpenDroneMap/drone_dataset_brighton_beach)
repository, published under the **BSD 2-Clause licence**. They are included unmodified, together
with the licence text (`LICENSE.txt`) and a `README.txt` that repeats this credit. Keep the licence
with the photographs if you copy or share them.

A small synthetic data set with known camera poses, for testing rather than for looking at, is
described at the end of [First project in the app](first-project-gui.md#no-photographs-at-hand).
