/** @type {import('tailwindcss').Config} */
export default {
  content: ["./index.html", "./src/**/*.{js,jsx}"],
  theme: {
    extend: {
      colors: {
        navy: { 950: "#070d1c", 900: "#0a1124", 800: "#101a33", 700: "#16233f" },
        charcoal: { 900: "#0d111b", 800: "#141a27", 700: "#1c2433", 600: "#273146" },
        electric: { 400: "#5b9bff", 500: "#2f7bff", 600: "#1f63e0" },
        violet: { 400: "#a78bfa", 500: "#8b5cf6", 600: "#7340e8" },
      },
      fontFamily: {
        display: ["Sora", "ui-sans-serif", "system-ui", "sans-serif"],
        sans: ["'IBM Plex Sans'", "ui-sans-serif", "system-ui", "sans-serif"],
        mono: ["'IBM Plex Mono'", "ui-monospace", "monospace"],
      },
    },
  },
  plugins: [],
};
