import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';
import { JsonTree } from '../../chrome/JsonTree';
import { neuronpediaHref } from '../../chrome/NeuronpediaLink';
import { StoredSymbolTable } from './LiveSymbols';
import { FeatureGraph } from './FeatureGraph';

const link = { url: 'https://www.neuronpedia.org/model/0-source/42', verified: 'supplied' };
const number = { value: 0.25, authority: 'derived-exact', proof: 'P19' };
const components = [
  {
    binding: 'country',
    cell: 'cache.L1.v[kv0,row=2]',
    consumer: 't4.M[4,9]',
    cell_to_consumer: number,
    rounding_to_consumer: number,
    components: [
      {
        component: 'feature[42]',
        feature: 42,
        activation: number,
        to_consumer: number,
        neuronpedia: link,
      },
      { component: 'error', to_consumer: number },
      { component: 'bdec', to_consumer: number },
      { component: 'other_features', to_consumer: number },
    ],
  },
];

describe('feature component graph', () => {
  it('keeps dictionary links, carrier, consumer, error and rounding visible in recorded tables', () => {
    const html = renderToStaticMarkup(<StoredSymbolTable result={{ components }} />);
    expect(html).toContain('aria-label="feature component graphs"');
    expect(html).toContain(`href="${link.url}"`);
    expect(html).toContain('target="_blank" rel="noopener noreferrer"');
    for (const text of [
      'cache.L1.v[kv0,row=2]',
      't4.M[4,9]',
      'error',
      'bdec',
      'other_features',
      'rounding',
    ]) {
      expect(html).toContain(text);
    }
    expect(html).toContain('not finite intervention effects');
    expect(html).toContain('data-ev="derived-exact"');
  });

  it('shows unresolved identity instead of silently omitting a feature', () => {
    const missing = [
      {
        ...components[0],
        components: [
          { feature: 2, neuronpedia: { state: 'unresolved', reason: 'no source mapping' } },
        ],
      },
    ];
    const html = renderToStaticMarkup(<FeatureGraph components={missing} />);
    expect(html).toContain('feature 2');
    expect(html).toContain('Neuronpedia unavailable: no source mapping');
    expect(html).not.toContain('<a ');
  });

  it('also renders links from graph/record inspector metadata', () => {
    const html = renderToStaticMarkup(<JsonTree value={link} name="neuronpedia" />);
    expect(html).toContain(`href="${link.url}"`);
  });

  it.each([
    'javascript:alert(1)',
    'https://evil.test/a/b/1',
    'https://www.neuronpedia.org.evil/a/b/1',
    'https://www.neuronpedia.org/a/../1',
    'https://www.neuronpedia.org/a/b/1?redirect=evil',
  ])('refuses unsafe external URL %s', (url) => {
    expect(neuronpediaHref({ url })).toBeNull();
  });
});
