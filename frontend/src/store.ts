import { create } from "zustand";
import { persist } from "zustand/middleware";

export type Language = "de" | "en";
export type Theme = "dark" | "light";

interface UiState {
  language: Language;
  theme: Theme;
  setLanguage: (language: Language) => void;
  setTheme: (theme: Theme) => void;
}

/** What the reader chose; kept in this browser only. */
export const useUi = create<UiState>()(
  persist(
    (set) => ({
      language: "de",
      theme: "dark",
      setLanguage: (language) => set({ language }),
      setTheme: (theme) => set({ theme }),
    }),
    { name: "drowsyfusion-ui" },
  ),
);
