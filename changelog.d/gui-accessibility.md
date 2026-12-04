Added

- **Accessibility, keyboard map and focus order in the GUI (WP-14.23).** Every dock, pane,
  tab bar, table, list, tree, button, text field and the status strip's job pill now has an
  accessible name, and the 3-D viewport reports the Canvas role with a description of its
  projection and keys. The dock title bars' close buttons are named "Toggle <Pane>". Tab walks
  menu bar, Workspace, centre view, Photos / Log / Console, Properties / Reference and the status
  strip in that order; F6 and Shift+F6 jump between panes and Ctrl+Tab / Ctrl+Shift+Tab switch the
  centre tabs (Control+Tab on macOS). Job state changes (queued, running, succeeded, cancelled,
  failed with its reason) are announced to screen readers through the job pill. A token test
  checks that every text/background pair of the style sheet reaches the WCAG 2.1 AA contrast of
  4.5:1 in both themes and all three accent variants, and `engine/docs/gui-keyboard-map.md`
  lists every shortcut, kept true by a test.
