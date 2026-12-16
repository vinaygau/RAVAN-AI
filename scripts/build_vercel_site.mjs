/** Assemble the static showcase and research dashboard for Vercel. */

import { cp, copyFile, mkdir, rm } from 'node:fs/promises';
import { fileURLToPath } from 'node:url';
import path from 'node:path';

const scriptDir = path.dirname(fileURLToPath(import.meta.url));
const root = path.resolve(scriptDir, '..');
const output = path.join(root, 'dist');

await mkdir(output, { recursive: true });
await rm(path.join(output, 'game'), { recursive: true, force: true });
await copyFile(path.join(root, 'site', 'index.html'), path.join(output, 'index.html'));
await copyFile(path.join(root, 'site', 'style.css'), path.join(output, 'style.css'));
await cp(path.join(root, 'site', 'game'), path.join(output, 'game'), { recursive: true });
await cp(path.join(root, 'dashboard'), path.join(output, 'dashboard'), { recursive: true });
await cp(path.join(root, 'data', 'phase9'), path.join(output, 'data', 'phase9'), { recursive: true });
await cp(path.join(root, 'assets', 'screenshots'), path.join(output, 'assets', 'screenshots'), { recursive: true });
await cp(path.join(root, 'assets', 'videos'), path.join(output, 'assets', 'videos'), { recursive: true });

// The CLI may have linked this generated output directory before building it.
for (const generatedVercelFile of ['.vercel', '.env.local', '.gitignore']) {
  await rm(path.join(output, generatedVercelFile), { recursive: true, force: true });
}

console.log(`Prepared static Vercel site at ${output}`);
console.log('Routes: /, /game/, /dashboard/, /assets/videos/ravan-ai-simulation-demo.mp4');
