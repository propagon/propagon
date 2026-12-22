// Follows the phone's log, takes a picture at every "look" and ends with the self-test's result.
//   node tests/watch.mjs PICTURES android | ios
import { execFileSync, spawn } from 'node:child_process';
import fs from 'node:fs';
import path from 'node:path';
import readline from 'node:readline';

const [dir, phone] = process.argv.slice(2), ID = 'com.juliaspace.propagon';
fs.mkdirSync(dir, { recursive: true });
let log;
if (phone === 'android') {
  execFileSync('adb', ['logcat', '-c']);
  log = spawn('adb', ['logcat', '-v', 'raw']);
  execFileSync('adb', ['shell', 'am', 'start', '-n', `${ID}/.MainActivity`]);
} else log = spawn('xcrun', ['simctl', 'launch', '--console-pty', '--terminate-running-process', 'booted', ID]);
const shot = n => { const f = path.join(dir, `${phone}-${n}.png`); if (phone === 'android') fs.writeFileSync(f, execFileSync('adb', ['exec-out', 'screencap', '-p'], { maxBuffer: 1 << 27 })); else execFileSync('xcrun', ['simctl', 'io', 'booted', 'screenshot', f]); };
const all = fs.createWriteStream(path.join(dir, `${phone}.log`));
const end = c => { try { shot('end'); } catch (e) { console.error(e.message); } log.kill(); process.exit(c); };
const timer = setTimeout(() => { console.log('no result after 12 minutes'); end(1); }, 12 * 60e3);
const read = line => {
  all.write(line + '\n');
  const m = /SELFTEST (.*)/.exec(line); if (!m) return;
  const t = m[1].replace(/["\r]*$/, ''); console.log(t);
  if (t.startsWith('look ')) try { shot(t.slice(5).trim()); } catch (e) { console.error(e.message); }
  if (t.startsWith('done ')) { clearTimeout(timer); end(t.trim() === 'done 0' ? 0 : 1); }
};
readline.createInterface({ input: log.stdout }).on('line', read);
readline.createInterface({ input: log.stderr }).on('line', l => all.write(l + '\n'));
