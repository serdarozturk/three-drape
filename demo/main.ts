import './page.css';

/*
 * The page is the showcase: the dress demo runs in the widget on it. Two other scenes take the
 * whole window and are for checking and measuring: `/?selftest` (WebGPU against the CPU
 * reference) and `/?sheet` (the reference's cloth-sphere scene).
 */
const query = new URLSearchParams(location.search);
const element = (id: string) => document.getElementById(id)!;
if (query.has('selftest') || query.has('sheet')) {
  document.body.classList.add('bare');
  element('stats').hidden = false;
  document.body.append(element('stats'));
  if (query.has('selftest')) import('./selftest').then((module) => module.run());
  else import('./sheet').then((module) => module.run());
} else {
  import('./character').then((module) => module.run({
    stage: element('stage'), stats: element('stats'), status: element('status'), controls: element('controls'),
  }));
}
