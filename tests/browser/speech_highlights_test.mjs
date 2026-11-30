import test from 'node:test';
import assert from 'node:assert/strict';
import {speechMatchText, speechSearchOffset} from '../../kidi-ui/ui/speech-highlights.js';

test('speech highlights match visible Markdown without matching hidden URLs', () => {
    assert.equal(speechMatchText('A **bright** [star](https://example.com).'), 'abrightstar');
    assert.equal(speechMatchText('Hello, world!'), 'helloworld');
    assert.equal(speechMatchText('caf\u00e9'), speechMatchText('cafe\u0301'));
    assert.equal([...'\u039a\u039f\u03a3\u039c\u039f\u03a3'].map(speechMatchText).join(''),
        speechMatchText('\u039a\u039f\u03a3\u039c\u039f\u03a3'));
    assert.equal(speechSearchOffset('One, two! Three.', 10), speechMatchText('One, two!').length);
});
