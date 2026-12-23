// Light or dark: the page gets data-mode before anything is drawn. data-look is the choice: auto (the system's), light or dark.
(() => {
const root = document.documentElement, system = matchMedia('(prefers-color-scheme: light)');
function apply() {
  const mode = root.dataset.look === 'auto' ? (system.matches ? 'light' : 'dark') : root.dataset.look;
  if (mode === root.dataset.mode) return;
  root.dataset.mode = mode; window.dispatchEvent(new CustomEvent('look', { detail: mode === 'light' }));
}
system.addEventListener('change', apply);
window.setLook = look => { root.dataset.look = look; apply(); };
apply();
})();
