import { defineConfig } from 'vite';

// A relative base: the built page works at any path (GitHub Pages serves it under /three-drape/).
export default defineConfig({
  base: './',
  server: { port: 5183, strictPort: false },
});
