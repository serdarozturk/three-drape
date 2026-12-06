/**
 * Runs the test files side by side, one process each, and prints their output in a fixed order.
 * The two long cloth simulations of cpu.test.ts get a process of their own.
 */
import { spawn } from 'node:child_process';
import { fileURLToPath } from 'node:url';

const runs = [
  ['mesh.test.ts'],
  ['cpu.test.ts', 'quick'],
  ['cpu.test.ts', 'drape'],
  ['cpu.test.ts', 'carry'],
];
const started = performance.now();
const results = await Promise.all(runs.map(([file, ...parts]) => new Promise<{ output: string; code: number }>((resolve) => {
  const child = spawn(process.execPath, ['--import', 'tsx', fileURLToPath(new URL(file, import.meta.url)), ...parts]);
  let output = '';
  child.stdout.on('data', (chunk) => { output += chunk; });
  child.stderr.on('data', (chunk) => { output += chunk; });
  child.on('close', (code) => resolve({ output, code: code ?? 1 }));
})));
for (const { output } of results) process.stdout.write(output);
const failed = results.filter(({ code }) => code !== 0).length;
console.log(`${failed ? `${failed} of ${runs.length} test processes FAILED` : 'all passed'} in ${((performance.now() - started) / 1000).toFixed(0)} s`);
process.exit(failed ? 1 : 0);
