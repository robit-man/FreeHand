async (page) => {
  const { url, query, maxPages } = FREEHAND_SITE_SEARCH_INPUT;
  const phrase = query.toLowerCase();
  const terms = [...new Set(phrase.split(/\s+/))];
  const hits = [];
  let searched = 0;
  let unavailable = 0;
  const tab = await page.context().newPage();
  try {
    const { origin, href } = await tab.evaluate((value) => {
      const parsed = new URL(value);
      return { origin: parsed.origin, href: parsed.href };
    }, url);
    const sameOrigin = (address) => address.startsWith(origin + "/");
    const pending = [href];
    const seen = new Set(pending);
    await tab.route("**/*", (route) => sameOrigin(route.request().url()) ? route.continue() : route.abort());
    for (let i = 0; i < maxPages && i < pending.length; i++) {
      let result;
      try {
        const response = await tab.goto(pending[i], { waitUntil: "domcontentloaded", timeout: 5000 });
        if (!response?.ok() || !sameOrigin(tab.url())) {
          unavailable++;
          continue;
        }
        await tab.waitForLoadState("networkidle", { timeout: 1000 }).catch(() => {});
        result = await tab.evaluate(() => ({
          title: document.title.slice(0, 200),
          text: (document.querySelector("main") || document.body)?.innerText.slice(0, 65000) || "",
          links: [...document.querySelectorAll("a[href]")].slice(0, 120).map((link) => link.href),
        }));
      } catch {
        unavailable++;
        continue;
      }
      searched++;
      for (const href of result.links) {
        const link = href.split("#", 1)[0];
        if (sameOrigin(link) && !seen.has(link)) {
          seen.add(link);
          pending.push(link);
        }
      }
      const text = result.text.replace(/\s+/g, " ").trim();
      const lowered = text.toLowerCase();
      const title = result.title.toLowerCase();
      const matches = terms.filter((term) => lowered.includes(term) || title.includes(term));
      if (!matches.length) continue;
      const at = Math.max(0, lowered.indexOf(phrase) >= 0 ? lowered.indexOf(phrase) : lowered.indexOf(matches[0]));
      const snippet = text.slice(Math.max(0, at - 55), at + 185);
      const score = matches.length + (lowered.includes(phrase) ? 2 : 0) + (title.includes(phrase) ? 2 : 0);
      hits.push({ score, title: result.title, url: tab.url(), snippet });
    }
  } finally {
    await tab.close();
  }
  const results = hits.sort((a, b) => b.score - a.score).slice(0, 8)
    .map(({ title, url, snippet }) => ({ title, url, snippet }));
  return { searched, unavailable, results };
};
