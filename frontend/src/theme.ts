import { useEffect, useState } from 'react';

export type ThemePreference = 'system' | 'light' | 'dark';
const key = 'myowncal_theme';

export function getThemePreference(): ThemePreference {
  try {
    const saved = localStorage.getItem(key);
    return saved === 'light' || saved === 'dark' ? saved : 'system';
  } catch {
    return 'system';
  }
}

export function applyTheme(preference: ThemePreference) {
  const systemDark = window.matchMedia('(prefers-color-scheme: dark)').matches;
  document.documentElement.dataset.theme = preference === 'system' ? (systemDark ? 'dark' : 'light') : preference;
}

export function useThemePreference() {
  const [preference, setPreference] = useState(getThemePreference);
  useEffect(() => {
    const media = window.matchMedia('(prefers-color-scheme: dark)');
    const sync = () => {
      const stored = getThemePreference();
      setPreference(stored);
      applyTheme(stored);
    };
    media.addEventListener('change', sync);
    window.addEventListener('storage', sync);
    sync();
    return () => {
      media.removeEventListener('change', sync);
      window.removeEventListener('storage', sync);
    };
  }, []);
  const change = (next: ThemePreference) => {
    try {
      if (next === 'system') localStorage.removeItem(key);
      else localStorage.setItem(key, next);
    } catch { /* Keep the selection for this page when storage is unavailable. */ }
    setPreference(next);
    applyTheme(next);
  };
  return [preference, change] as const;
}
