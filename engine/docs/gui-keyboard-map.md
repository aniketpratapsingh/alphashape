# alphashape GUI keyboard map

Every shortcut the main window defines. `Accessibility.ShortcutDocUpToDate` parses the table
below and fails when a shortcut exists that is not listed, or when a listed shortcut is gone or
has different keys, so this file cannot drift from the code.

The first column is the object name of the action (or shortcut). In the second column,
`standard: <name>` means the platform's standard key for that role (`QKeySequence::StandardKey`),
so the exact keys follow the platform's conventions; anything else is the literal key sequence.
Add a row when you add a shortcut; there is no other list to update.

## Moving around

| Id | Keys | What it does |
|---|---|---|
| `shortcut.pane.next` | F6 | Focus the next pane: Workspace, centre view, Photos / Log / Console / Queue, Properties / Reference, status strip |
| `shortcut.pane.previous` | Shift+F6 | Focus the previous pane |
| `shortcut.tab.next` | Ctrl+Tab | Next centre tab (Model, Photo). On macOS this is Control+Tab; Command+Tab belongs to the system |
| `shortcut.tab.previous` | Ctrl+Shift+Tab | Previous centre tab (Control+Shift+Tab on macOS) |

Tab and Shift+Tab walk the focus chain: menu bar, Workspace, centre view, Photos / Log /
Console / Queue, Properties / Reference, status strip. Alt plus the underlined letter opens a menu
(File, Edit, View, Workflow, Tools, Help); arrow keys move within it and Enter runs the entry.

## Project and editing

| Id | Keys | What it does |
|---|---|---|
| `action.file.new` | standard: New | New project |
| `action.file.open` | standard: Open | Open a project |
| `action.file.save` | standard: Save | Save |
| `action.file.save_as` | standard: SaveAs | Save As |
| `action.file.close` | standard: Close | Close the project |
| `action.file.quit` | standard: Quit | Quit |
| `action.edit.undo` | standard: Undo | Undo the last edit |
| `action.edit.redo` | standard: Redo | Redo |
| `action.edit.preferences` | standard: Preferences | Preferences |
| `action.photos.disable` | standard: Delete | Disable the selected photos (Photos pane only) |
| `action.help.contents` | standard: HelpContents | Help contents (F1 on Windows and Linux) |

## Viewport (when it has focus)

These are key handlers of the 3-D view, not menu actions: F fits the scene, P or 5 toggles
between perspective and orthographic, Escape cancels a region edit in progress.

## Photo view mask tools (when the Photo view has focus)

Key handlers of the Photo view while a mask tool is active, not menu actions: Escape cancels
the shape in progress; `[` and `]` shrink and grow the brush by about 10 %; Enter (or a double
click) closes the intelligent-scissors outline. Holding Shift while drawing adds to the mask,
Alt subtracts; with neither, the mode chosen in the tools panel applies.

## Tools menu entries without shortcuts

Reduce Overlap, Render Images, Show Matching Graph, Clean / Thin / Filter Tie Points, Reset
Alignment, Align Selected Cameras, Align by Reference, Camera Components and Camera Group Rig
(`action.tools.reduce_overlap`, `action.tools.render_images`, `action.tools.show_match_graph`,
`action.tools.clean_tie_points`, `action.tools.thin_tie_points`,
`action.tools.filter_tie_points`, `action.tools.reset_alignment`,
`action.tools.align_selected_cameras`, `action.tools.align_by_reference`,
`action.tools.components`, `action.tools.camera_group_rig`) have no shortcut; reach them
with Alt+T and the arrow keys. The Match Photos and Build Depth Maps dialogs have a Preset
selector (Tab to it, arrow keys change the choice).
