(() => {
  "use strict";

  const key = "fcc-admin-appearance-v1";
  const themes = new Set(["bluebird", "midnight", "terminal", "paper"]);
  const densities = new Set(["comfortable", "compact"]);
  const themeAccents = {
    bluebird: "#176fce",
    midnight: "#5daeff",
    terminal: "#57e394",
    paper: "#b85b37",
  };
  const root = document.documentElement;
  const preferences = { theme: "bluebird", accent: null, density: "comfortable" };

  function isAccent(value) {
    return typeof value === "string" && /^#[\da-f]{6}$/i.test(value);
  }

  function readPreferences() {
    try {
      const saved = JSON.parse(localStorage.getItem(key) || "null");
      if (!saved || typeof saved !== "object" || Array.isArray(saved)) return;
      if (themes.has(saved.theme)) preferences.theme = saved.theme;
      if (isAccent(saved.accent)) preferences.accent = saved.accent.toLowerCase();
      if (densities.has(saved.density)) preferences.density = saved.density;
    } catch {
      return;
    }
  }

  function applyPreferences() {
    root.dataset.theme = preferences.theme;
    root.dataset.density = preferences.density;
    if (preferences.accent) {
      root.style.setProperty("--user-accent", preferences.accent);
    } else {
      root.style.removeProperty("--user-accent");
    }
  }

  readPreferences();
  applyPreferences();

  document.addEventListener(
    "DOMContentLoaded",
    () => {
      const themeSelect = document.getElementById("appearanceTheme");
      const accentInput = document.getElementById("appearanceAccent");
      const densitySelect = document.getElementById("appearanceDensity");
      const resetButton = document.getElementById("appearanceReset");
      const status = document.getElementById("appearanceStatus");
      if (!themeSelect || !accentInput || !densitySelect || !resetButton || !status)
        return;

      themeSelect.value = preferences.theme;
      accentInput.value = preferences.accent || themeAccents[preferences.theme];
      densitySelect.value = preferences.density;

      function save() {
        applyPreferences();
        try {
          localStorage.setItem(key, JSON.stringify(preferences));
          status.textContent = "";
        } catch {
          status.textContent = "Applied for this visit; browser storage is unavailable.";
        }
      }

      themeSelect.addEventListener("change", () => {
        preferences.theme = themes.has(themeSelect.value)
          ? themeSelect.value
          : "bluebird";
        if (!preferences.accent)
          accentInput.value = themeAccents[preferences.theme];
        save();
      });
      accentInput.addEventListener("input", () => {
        preferences.accent = isAccent(accentInput.value)
          ? accentInput.value.toLowerCase()
          : null;
        save();
      });
      densitySelect.addEventListener("change", () => {
        preferences.density = densities.has(densitySelect.value)
          ? densitySelect.value
          : "comfortable";
        save();
      });
      resetButton.addEventListener("click", () => {
        preferences.theme = "bluebird";
        preferences.accent = null;
        preferences.density = "comfortable";
        themeSelect.value = preferences.theme;
        accentInput.value = themeAccents[preferences.theme];
        densitySelect.value = preferences.density;
        save();
      });
    },
    { once: true },
  );
})();
