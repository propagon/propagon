// The Twin workspace: the page of propagon.twin, a 3D editor and the live view of a network.
// Its calls go to a process of its own; the window opens and saves its files.
let twin = null, twinOpening = null, twinStarts = 0;
const twinBackend = { async call(name, args = {}) {
  const r = await api('twin', { name, args });
  if (twinStarts && r.start !== twinStarts) setTimeout(() => guard(twinAgain));
  twinStarts = r.start;
  if (r.error) throw new Error(r.error);
  return r.ok;
} };
function openTwin() {
  if (!twinOpening) {
    status('Starting', false, 'twin');
    twinOpening = PropagonStudio.open($('twin'), twinBackend, { app: true }).then(s => { twin = s; status('', false, 'twin'); }, e => { twinOpening = null; throw e; });
  }
  return twinOpening.then(() => twin.view.canvas.focus({ preventScroll: true }));
}
// its process ended, for example without memory, and has started again with the site as it was
async function twinAgain() {
  if (twin) twin.close();
  twin = twinOpening = null; await openTwin();
  twin.say('The twin ended unexpectedly and has started again with your site.', true);
}

async function twinLeave() {
  if (!(await api('twin_file')).unsaved) return true;
  const a = await ask('Save the changes to this site?', 'They are lost if you go on without saving.', [['cancel', 'Cancel'], ['drop', "Don't save"], ['save', 'Save']]);
  return a === 'drop' || (a === 'save' && await twinSave());
}
async function twinSave(other = false) {
  if (twin.trial) { twin.say('Take over or discard the changes that you are trying first.', true); return false; }
  const r = await api('twin_save', { other }); if (r) status('Saved ' + base(r.saved), false, 'twin');
  return !!r;
}
const twinNow = name => { status('', false, 'twin'); return twin.renew(name); };       // it has another site
const inTwin = {
  async new() {
    if (!await twinLeave()) return;
    const a = await ask('New site', 'Start with nothing, or with a piece of Chicago and three masts?', [['cancel', 'Cancel'], ['sample', 'Chicago'], ['empty', 'Empty site']]);
    if (a !== 'cancel') { await api('twin_new', { sample: a === 'sample' }); await twinNow(a === 'sample' ? 'Chicago' : 'New site'); }
  },
  async open() { if (!await twinLeave()) return; const r = await api('twin_open'); if (r) await twinNow(r.opened); },
  mapfile: () => inTwin.open(), save: () => twinSave(), saveas: () => twinSave(true),
  async place() { if (await twinLeave()) own.place(); },
  undo: () => twin.back('undo'), redo: () => twin.back('redo'), fit: () => twin.fit(), view2: () => twin.fromAbove(true), view3: () => twin.fromAbove(false),
  run: () => twin.now.live ? twin.call('run', { on: true }) : twin.startPractice(), stop: () => twin.now.live && twin.call('run', { on: false }),
};
for (const [name, fn] of Object.entries(inTwin)) { const other = actions[name]; actions[name] = async (...a) => { if (ws !== 'twin') return other(...a); await openTwin(); return fn(...a); }; }
$('b-t-place').onclick = () => act('place');
// the map and the transmitters of the Channel workspace, each transmitter as a mast with three cells
actions.totwin = async () => { await openTwin(); if (!await twinLeave()) return; const r = await api('twin_setup', { setup: S }); go('twin'); await twinNow(r.opened); };
$('b-totwin').onclick = () => act('totwin');
