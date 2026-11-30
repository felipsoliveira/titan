import { test } from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import ts from '../desktop/node_modules/typescript/lib/typescript.js';
const path = new URL('../desktop/src/lib/exploration.ts', import.meta.url);
async function subject() {
  assert.ok(fs.existsSync(path), 'frontend exploration helpers must exist');
  const source = ts.transpileModule(fs.readFileSync(path, 'utf8'), { compilerOptions: { target: ts.ScriptTarget.ES2022, module: ts.ModuleKind.ES2022 } }).outputText;
  return import(`data:text/javascript;base64,${Buffer.from(source).toString('base64')}`);
}
test('selection work is serialized and only the latest response can commit', async () => {
  const { SelectionQueue } = await subject();
  assert.equal(typeof SelectionQueue, 'function');
  const queue = new SelectionQueue();
  let release; const gate = new Promise(r => { release = r; });
  const calls = [], committed = [];
  const first = queue.run(async current => { calls.push(1); await gate; if (current()) committed.push(1); });
  await Promise.resolve();
  const second = queue.run(async current => { calls.push(2); if (current()) committed.push(2); });
  assert.deepEqual(calls, [1]);
  release(); await Promise.all([first, second]);
  assert.deepEqual(calls, [1, 2]); assert.deepEqual(committed, [2]);
  const third = queue.run(async current => { if (current()) committed.push(3); });
  queue.invalidate(); await third; assert.deepEqual(committed, [2]);
  await assert.rejects(queue.run(async () => { throw Error('offline'); }));
  await queue.run(async current => { assert.ok(current()); });
});
test('local results exclude unrelated whole-structure H-bonds and coordination', async () => {
  const { localizeAnalysis } = await subject();
  assert.equal(typeof localizeAnalysis, 'function');
  const result = { kind: 'hydrogen_bonds', hits: [{atom_indices: [1, 2], residue_ids: ['A']}, {atom_indices: [8, 9], residue_ids: ['B']}], segments: [[1, 2], [8, 9]], limitations: ['geometry only'], truncated: true };
  const local = localizeAnalysis(result, [2]);
  assert.deepEqual(local.hits, [result.hits[0]]); assert.deepEqual(local.segments, [[1, 2]]);
  assert.deepEqual(local.limitations, result.limitations); assert.equal(local.truncated, true);
  assert.equal(result.hits.length, 2);
});
test('shell exposes Fetch, automatic exploration, and opt-out framing', async () => {
  const app = fs.readFileSync(new URL('../desktop/src/App.tsx', import.meta.url), 'utf8');
  const hook = fs.readFileSync(new URL('../desktop/src/lib/useWorkspace.ts', import.meta.url), 'utf8');
  assert.match(app, /<FetchControl/);
  assert.match(app, /Focus on selection/);
  assert.match(app, /<ExplorationPanel/);
  assert.match(hook, /workspace\.depiction\(\{ atom_index: atomIndex \}\)/);
  assert.match(hook, /SelectionQueue/);
});
test('Fetch accepts a PDB ID or PyMOL-style command, rejects malformed input', async () => {
  const { parseFetchInput } = await subject();
  assert.equal(parseFetchInput('fetch 1abc'), '1abc');
  assert.equal(parseFetchInput('  1ABC  '), '1ABC');
  for (const text of ['', 'fetch', '1abc extra', '../1abc', 'abcd', 'fetch 1abc; quit']) assert.throws(() => parseFetchInput(text), /PDB/);
});
test('fetch errors read as advice, not as a backend traceback', async () => {
  const { explainFetchError, parseFetchInput } = await subject();
  assert.equal(typeof explainFetchError, 'function');
  const notFound = explainFetchError('backend error [StructureFetchError]: PDB identifier was not found at RCSB (HTTP 404)', '1abc');
  assert.match(notFound, /1ABC/); assert.match(notFound, /not in the PDB/i); assert.match(notFound, /1crn/);
  assert.doesNotMatch(notFound, /backend error|StructureFetchError|HTTP 404/);
  assert.match(explainFetchError('backend error [FetchTooLarge]: RCSB structure exceeds 33554432 byte limit', '8glv'), /32 MB/);
  assert.match(explainFetchError('backend error [StructureFetchError]: Cannot reach RCSB: [Errno -3] Temporary failure in name resolution', '1crn'), /connection|internet|reach/i);
  assert.match(explainFetchError('backend error [FetchTimeout]: RCSB connection/read timed out', '1crn'), /too long|timed out/i);
  assert.equal(explainFetchError('something odd', '1crn'), 'something odd');
  // the example in the hint must be a real entry: 1abc does not exist at RCSB, and people type what they are shown
  assert.throws(() => parseFetchInput('nonsense'), (e) => /1crn/.test(e.message) && !/1abc/.test(e.message));
});
test('the fetch field shows a real entry as its example', () => {
  const field = fs.readFileSync(new URL('../desktop/src/components/FetchControl.tsx', import.meta.url), 'utf8');
  assert.doesNotMatch(field, /1abc/);
  assert.match(field, /placeholder="1crn · P69905"/);
});
test('Fetch also takes a UniProt accession (AlphaFold DB), alone or with a command word', async () => {
  const { parseFetchInput, explainFetchError } = await subject();
  assert.equal(parseFetchInput('P69905'), 'P69905');
  assert.equal(parseFetchInput('  p69905 '), 'P69905');
  assert.equal(parseFetchInput('fetch Q8N158'), 'Q8N158');
  assert.equal(parseFetchInput('alphafold A0A024R161'), 'A0A024R161');
  assert.equal(parseFetchInput('af P0DTD1'), 'P0DTD1');
  assert.equal(parseFetchInput('1crn'), '1crn');                       // a PDB code is still a PDB code
  for (const text of ['P6990', 'P69905 extra', '../P69905', 'alphafold', 'af 1crn x']) assert.throws(() => parseFetchInput(text), /PDB|UniProt/);
  assert.match(explainFetchError('backend error [StructureFetchError]: Q8N158 is not in the AlphaFold DB (HTTP 404)', 'Q8N158'), /Q8N158 is not in the AlphaFold DB/);
});
test('Fetch reads an assembly request: "1hho assembly 1", "fetch 4hhb bio 2", "1crn assembly"', async () => {
  const { parseFetchRequest, parseFetchInput } = await subject();
  assert.deepEqual(parseFetchRequest('1hho assembly 1'), { id: '1hho', assembly: 1 });
  assert.deepEqual(parseFetchRequest('fetch 4HHB bio 2'), { id: '4HHB', assembly: 2 });
  assert.deepEqual(parseFetchRequest('  1crn   biounit  3 '), { id: '1crn', assembly: 3 });
  assert.deepEqual(parseFetchRequest('1crn assembly'), { id: '1crn', assembly: 1 });      // the word alone means the first
  assert.deepEqual(parseFetchRequest('1crn'), { id: '1crn', assembly: null });
  assert.deepEqual(parseFetchRequest('alphafold P69905'), { id: 'P69905', assembly: null });
  for (const text of ['1crn assembly 0', '1crn assembly 1000', '1crn assembly x', '1crn assembly 1.5', 'P69905 assembly 1', '1crn bio 1 extra', 'assembly 1'])
    assert.throws(() => parseFetchRequest(text), /assembl|PDB|UniProt/i, text);
  assert.equal(parseFetchInput('1crn'), '1crn');
});
test('an unknown assembly says so', async () => {
  const { explainFetchError } = await subject();
  assert.match(explainFetchError('backend error [StructureFetchError]: 1CRN has no assembly 2 at RCSB (HTTP 404); most entries have assembly 1', '1crn'), /1CRN has no assembly 2/);
});
