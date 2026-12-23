/* Reveal the new logo once per tab and land it on the sidebar when the sidebar is visible. */
(function splash() {
  "use strict";
  if (navigator.webdriver || matchMedia("(prefers-reduced-motion: reduce)").matches) return;
  const key = "freehand.splashed";
  try {
    if (sessionStorage.getItem(key)) return;
    sessionStorage.setItem(key, "1");
  } catch { /* storage refused: show it */ }

  const root = document.documentElement;
  const sidebar = document.querySelector("#side .logo");
  const logo = sidebar.cloneNode(true);
  const overlay = document.createElement("div");
  overlay.id = "splash";
  overlay.setAttribute("aria-hidden", "true");
  overlay.append(logo);
  document.body.prepend(overlay);
  root.classList.add("splashing");

  const life = new AbortController();
  function finish() {
    life.abort();
    overlay.remove();
    root.classList.remove("splashing");
  }
  overlay.addEventListener("click", finish, { signal: life.signal });
  window.addEventListener("keydown", finish, { signal: life.signal, capture: true });
  setTimeout(() => {
    if (life.signal.aborted) return;
    const from = logo.getBoundingClientRect(), to = sidebar.getBoundingClientRect();
    const visible = sidebar.closest("aside").getAttribute("aria-hidden") !== "true"
      && to.width > 0 && to.left >= 0 && to.right <= innerWidth && to.top >= 0 && to.bottom <= innerHeight;
    overlay.classList.add("landing");
    const end = visible ? { transform: `translate(${to.left - from.left}px, ${to.top - from.top}px)
      scale(${to.width / from.width}, ${to.height / from.height})` } : { opacity: 0 };
    const animation = logo.animate([{}, end], { duration: 460, easing: "ease-in-out", fill: "forwards" });
    animation.finished.then(() => { if (!life.signal.aborted) finish(); }, finish);
  }, 850);
})();
