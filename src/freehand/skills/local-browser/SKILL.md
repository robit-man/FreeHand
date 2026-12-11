---
name: local-browser
description: Open and interact with pages in a browser on this device.
disable-model-invocation: true
---

Run `freehand mcp tools local-browser` to see the available actions. Add the tool name to inspect its inputs.

```sh
freehand mcp call local-browser browser_navigate '{"url":"http://127.0.0.1:8000/"}'
freehand mcp call local-browser browser_snapshot
```

Use the current snapshot's element references for actions. Get a fresh snapshot after navigation or page changes.
Use a screenshot when you need the page's visual appearance. The vision tools accept viewport coordinates.
Use tab actions and key presses for navigation between pages and controls.

Tabs and cookies stay in the conversation's isolated browser. Five idle minutes end the session. Use
`browser_close` when done. Ask for headed mode if a person needs to watch or interact with the window.

For a site's own search box, open the site and interact with the search form. To look for words across a site
without sending the query to it, use `freehand mcp search-site URL "query"`. It reads a bounded set of rendered
pages in a temporary tab and returns matching URLs with snippets.
