import assert from 'node:assert/strict';
import test from 'node:test';
import {createHash} from 'node:crypto';
import {spawnSync} from 'node:child_process';
import {access, copyFile, mkdir, mkdtemp, readFile, readdir, realpath, rm, stat, symlink, writeFile} from 'node:fs/promises';
import {tmpdir} from 'node:os';
import {join} from 'node:path';
import {fileURLToPath} from 'node:url';
import {prepareWebLibraries} from '../../kidi-ui/tools/prepare-libs.mjs';

const root = fileURLToPath(new URL('../../', import.meta.url));
const vendored = ['acorn', 'acorn-walk', 'coi-serviceworker', 'js-yaml', 'lucide-static', 'readability'];

async function vendorSnapshot() {
    const files = {};
    for (const directory of vendored) {
        for (const entry of await readdir(join(root, 'kidi-ui/libs', directory), {recursive: true, withFileTypes: true})) {
            if (!entry.isFile()) continue;
            const path = join(entry.parentPath, entry.name);
            files[path] = {
                hash: createHash('sha256').update(await readFile(path)).digest('hex'),
                mtime: (await stat(path)).mtimeMs,
            };
        }
    }
    return files;
}

test('acquisition generates only Mermaid and PDF.js without changing vendored files', async t => {
    const destination = await mkdtemp(join(tmpdir(), 'kidi-web-dependencies-'));
    t.after(() => rm(destination, {recursive: true, force: true}));
    const vendors = await vendorSnapshot();
    await prepareWebLibraries();
    await prepareWebLibraries(destination);
    assert.deepEqual(await vendorSnapshot(), vendors);
    assert.deepEqual((await readdir(destination, {withFileTypes: true}))
        .filter(entry => entry.isDirectory()).map(entry => entry.name).sort(), ['mermaid', 'pdfjs']);
    const stamp = JSON.parse(await readFile(join(destination, '.stamp'), 'utf8'));
    for (const file of stamp.files) await access(join(destination, file));
    for (const [output, source] of [
        ['mermaid/mermaid.min.js', 'mermaid/dist/mermaid.min.js'],
        ['mermaid/LICENSE', 'mermaid/LICENSE'],
        ['pdfjs/pdf.min.mjs', 'pdfjs-dist/legacy/build/pdf.min.mjs'],
        ['pdfjs/pdf.worker.min.mjs', 'pdfjs-dist/legacy/build/pdf.worker.min.mjs'],
        ['pdfjs/cmaps/Adobe-Japan1-UCS2.bcmap', 'pdfjs-dist/cmaps/Adobe-Japan1-UCS2.bcmap'],
        ['pdfjs/standard_fonts/FoxitSerif.pfb', 'pdfjs-dist/standard_fonts/FoxitSerif.pfb'],
        ['pdfjs/standard_fonts/LICENSE_FOXIT', 'pdfjs-dist/standard_fonts/LICENSE_FOXIT'],
        ['pdfjs/standard_fonts/LICENSE_LIBERATION', 'pdfjs-dist/standard_fonts/LICENSE_LIBERATION'],
    ]) assert.deepEqual(await readFile(join(destination, output)), await readFile(join(root, 'kidi-ui/node_modules', source)));
    for (const directory of ['mermaid', 'pdfjs'])
        await access(join(destination, directory, 'LICENSE'));
    for (const directory of ['cmaps', 'standard_fonts']) {
        const expected = join(root, 'kidi-ui/node_modules/pdfjs-dist', directory);
        const actual = join(destination, 'pdfjs', directory);
        const files = await readdir(expected);
        assert.deepEqual((await readdir(actual)).sort(), files.sort());
        for (const file of files)
            assert.deepEqual(await readFile(join(actual, file)), await readFile(join(expected, file)));
    }

    const asset = join(destination, 'pdfjs/pdf.worker.min.mjs');
    const prepared = await stat(asset);
    await prepareWebLibraries(destination);
    assert.equal((await stat(asset)).mtimeMs, prepared.mtimeMs, 'unchanged acquisition must not restage assets');
    await rm(join(destination, 'pdfjs/cmaps/Adobe-Japan1-UCS2.bcmap'));
    await prepareWebLibraries(destination);
    await access(join(destination, 'pdfjs/cmaps/Adobe-Japan1-UCS2.bcmap'));
    assert.deepEqual(await vendorSnapshot(), vendors);
});

test('Android dependency mappings retain packaged licenses', async () => {
    for (const manifest of ['android/assets.txt']) {
        const source = await readFile(join(root, manifest), 'utf8');
        const mappings = new Map(source.trim().split('\n').map(line => line.split('\t')));
        for (const path of ['/icons/LICENSE.txt', '/liteapp/libs/marked/LICENSE', '/liteapp/libs/dompurify/LICENSE',
            '/liteapp/libs/dompurify/LICENSE-MPL', '/liteapp/libs/highlightjs/LICENSE', '/liteapp/libs/temml/LICENSE',
            '/libs/mermaid/LICENSE'])
            assert.ok(mappings.has(path), `${manifest} requires ${path}`);
    }
});

test('build setup omits test tools and preserves them after test setup', {
    skip: process.platform === 'win32' && 'uses a POSIX npm shim',
}, async t => {
    await prepareWebLibraries();
    const fixture = await realpath(await mkdtemp(join(tmpdir(), 'kidi-web-setup-')));
    t.after(() => rm(fixture, {recursive: true, force: true}));
    for (const directory of ['tools', 'bin', 'node_modules'])
        await mkdir(join(fixture, directory));
    for (const file of ['package.json', 'package-lock.json', 'tools/prepare-libs.mjs'])
        await copyFile(join(root, 'kidi-ui', file), join(fixture, file));
    for (const dependency of ['mermaid', 'pdfjs-dist'])
        await symlink(join(root, 'kidi-ui/node_modules', dependency), join(fixture, 'node_modules', dependency));
    await writeFile(join(fixture, 'bin/npm'), `#!${process.execPath}
import {appendFileSync, mkdirSync, readFileSync, writeFileSync} from 'node:fs';
const args = process.argv.slice(2);
appendFileSync('npm-calls.jsonl', JSON.stringify(args) + '\\n');
if (args.includes('--include=dev')) {
    const manifest = JSON.parse(readFileSync('package.json', 'utf8'));
    mkdirSync('node_modules/playwright', {recursive: true});
    writeFileSync('node_modules/playwright/package.json',
        JSON.stringify({version: manifest.devDependencies.playwright}));
}
`, {mode: 0o755});
    const prepare = (...args) => {
        const result = spawnSync(process.execPath, [join(fixture, 'tools/prepare-libs.mjs'), ...args], {
            env: {...process.env, PATH: `${join(fixture, 'bin')}:${process.env.PATH}`},
            encoding: 'utf8',
        });
        assert.ifError(result.error);
        assert.equal(result.status, 0, result.stderr);
    };
    prepare();
    await assert.rejects(access(join(fixture, 'node_modules/playwright')), {code: 'ENOENT'});
    prepare('--tests');
    await access(join(fixture, 'node_modules/playwright/package.json'));
    prepare();
    await access(join(fixture, 'node_modules/playwright/package.json'));
    const calls = (await readFile(join(fixture, 'npm-calls.jsonl'), 'utf8')).trim().split('\n').map(JSON.parse);
    assert.equal(calls.length, 2, 'build setup must reuse an installation that includes test tools');
    assert.ok(calls[0].includes('--omit=dev'));
    assert.ok(calls[1].includes('--include=dev'));
});
