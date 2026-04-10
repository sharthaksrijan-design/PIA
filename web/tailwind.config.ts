import type { Config } from "tailwindcss";

const config: Config = {
  content: [
    "./src/**/*.{js,ts,jsx,tsx,mdx}",
  ],
  theme: {
    extend: {
      colors: {
        background: "var(--background)",
        foreground: "var(--foreground)",
        identity: {
          teal: "#14b8a6",
          turquoise: "#40E0D0",
          lavender: "#E6E6FA",
          dark: "#0f172a",
        }
      },
    },
  },
  plugins: [],
};
export default config;
