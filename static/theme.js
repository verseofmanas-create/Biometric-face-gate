(() => {
  const root = document.documentElement;
  const key = "face-gate-theme";
  let theme = "light";

  try {
    const savedTheme = localStorage.getItem(key);
    if (savedTheme === "light" || savedTheme === "dark") {
      theme = savedTheme;
    } else if (window.matchMedia("(prefers-color-scheme: dark)").matches) {
      theme = "dark";
    }
  } catch (error) {
    if (window.matchMedia("(prefers-color-scheme: dark)").matches) {
      theme = "dark";
    }
  }

  root.dataset.theme = theme;
  const button = document.querySelector("[data-theme-toggle]");
  if (!button) return;

  const updateButton = () => {
    const darkMode = root.dataset.theme === "dark";
    button.textContent = darkMode ? "Light mode" : "Dark mode";
    button.setAttribute("aria-label", darkMode ? "Switch to light mode" : "Switch to dark mode");
    button.setAttribute("aria-pressed", String(darkMode));
  };

  button.addEventListener("click", () => {
    root.dataset.theme = root.dataset.theme === "dark" ? "light" : "dark";
    try {
      localStorage.setItem(key, root.dataset.theme);
    } catch (error) {
      // Theme still changes for this page when storage is unavailable.
    }
    updateButton();
  });

  updateButton();
})();
