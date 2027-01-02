---
template: home.html
title: Free, open-source photogrammetry software
description: "Free, open-source photogrammetry software. Turn drone and camera photos into orthomosaics, point clouds, 3D models and elevation maps on your own computer, offline, on macOS, Windows and Linux."
hide:
  - navigation
  - toc
faq:
  - q: Is alphashape free for commercial use?
    a: >-
      Yes. alphashape is released under the GNU General Public License, version 3 or later, so you
      can use it for any purpose, including paid work, with no licence fee, seat count or
      subscription. The licence's conditions apply when you pass the software, or a modified
      version of it, on to others: you must offer the source under the same licence. Your photos
      and the maps and models you make from them are your own files.
  - q: What hardware do I need?
    a: >-
      A computer running Windows 10 or 11 (x86-64), macOS on Apple silicon, or Linux (x86-64).
      A graphics card with a Vulkan driver speeds up the dense stages; without one, every task
      runs on the processor. The design target is a machine with 16 GB of memory, and the
      out-of-core switches keep big projects inside the memory limit you set. See
      <a href="getting-started/install/">Install</a> and
      <a href="guide/large-projects/">Large projects</a>.
  - q: Which cameras and drones can I use?
    a: >-
      Any camera or drone whose photos are JPEG, PNG or TIFF files. The focal length is read from
      the photo's EXIF data, and the GPS position from EXIF (or XMP when EXIF has none), so a
      drone's photos can georeference themselves. Other formats, such as camera raw files, are
      not read; convert them first. See <a href="guide/photos/">Importing photos</a>.
  - q: How accurate are the results?
    a: >-
      It depends on your photos, your camera and your ground control, and alphashape is still in
      early development, so it is not yet suitable for production surveys. The accuracy checks in
      the repository use a synthetic scene. With noisy camera GPS, 0.5 px image noise and 1 cm
      ground-control noise, the combined scenario measured 8.0 mm horizontal and 25.6 mm vertical
      error (26.9 mm total) on held-out check points. The scenarios and the method are on the
      <a href="guide/gcp-validation/">ground-control validation</a> page.
  - q: Does it work offline?
    a: >-
      Yes. Processing runs on your computer and never needs a network connection. The coordinate
      engine forces network access off, so a missing datum grid is reported as an error and is
      never downloaded. See <a href="guide/coordinate-systems/">Coordinate systems</a>.
  - q: Which operating systems are supported?
    a: >-
      macOS on Apple silicon (a .dmg), Windows 10 and 11 on x86-64 (an installer), and Linux on
      x86-64 as an AppImage for any distribution or a .deb package for Ubuntu 24.04. There is no
      Intel Mac build yet. The builds are not code-signed, so macOS and Windows ask for your
      approval on first launch.
  - q: Can I script it or run it on a server?
    a: >-
      Yes. The same tasks are available in the desktop app, in the <code>alphashape-cli</code>
      command-line tool and in the Python module (<code>pip install alphashape-photogrammetry</code>).
      A project started in one can be continued in another. See
      <a href="getting-started/first-project-cli/">the command-line guide</a>.
  - q: Is this the same as other apps called Alphashape?
    a: >-
      No. Other software also uses the name Alphashape, including a desktop photogrammetry app
      built on OpenDroneMap. This project is not affiliated with it. The official source code and
      downloads are only at
      <a href="https://github.com/aniketpratapsingh/alphashape">github.com/aniketpratapsingh/alphashape</a>,
      and the Python package is <code>alphashape-photogrammetry</code>.
---

<!-- The landing page is rendered by overrides/home.html from this front matter. -->
