import { Count } from '../../chrome/NumView';
import { NeuronpediaLink } from '../../chrome/NeuronpediaLink';
import { OpValue } from '../../chrome/OpValue';
import { int, isRec, recs, str } from '../../chrome/labelled';

/** Directed component → carrier → consumer graph from the sealed component table.
 * Links belong to dictionary features, never to an arbitrary head or residual node.
 */
export function FeatureGraph({ components }: { components: unknown }) {
  const bindings = recs(components);
  if (!bindings.length) return null;
  return (
    <section aria-label="feature component graphs" data-testid="feature-graphs">
      <h3>Feature components</h3>
      <p className="faint">
        Components → carrier → consumer. Shares use fixed attention and readout; they are not finite
        intervention effects. Neuronpedia identities are supplied metadata.
      </p>
      {bindings.map((binding, i) => (
        <div
          key={i}
          className="feature-graph"
          role="group"
          aria-label={`components of ${str(binding.binding) ?? i}`}
        >
          <div className="feature-graph-sources">
            {!recs(binding.components).length && (
              <span className="faint">
                Component rows unavailable in this view
                {binding.components_full ? ' (stored in a separate payload)' : ''}.
              </span>
            )}
            {recs(binding.components).map((c, j) => {
              const feature = int(c.feature);
              const ref = isRec(c.saelens) ? c.saelens : {};
              return (
                <div key={j} className="feature-graph-node">
                  <strong>
                    {str(c.component) ?? (feature === null ? 'component' : `feature ${feature}`)}
                  </strong>
                  {feature !== null && (
                    <>
                      {' '}
                      <NeuronpediaLink value={c.neuronpedia} />
                      <div className="faint">
                        {str(ref.release)} {str(ref.sae_id)} · feature <Count n={feature} />
                      </div>
                      <div>
                        activation <OpValue value={c.activation} what="activation" />
                      </div>
                    </>
                  )}
                  <div>
                    to consumer <OpValue value={c.to_consumer} what="component share" />
                  </div>
                </div>
              );
            })}
          </div>
          <span aria-label="components feed carrier">→</span>
          <div className="feature-graph-node">
            <strong>{str(binding.binding) ?? 'carrier'}</strong>
            <div>
              <code>{str(binding.cell)}</code>
            </div>
            <div>
              rounding <OpValue value={binding.rounding_to_consumer} what="rounding" />
            </div>
          </div>
          <span aria-label="carrier feeds consumer">→</span>
          <div className="feature-graph-node">
            <code>{str(binding.consumer) ?? 'consumer'}</code>
            <div>
              share <OpValue value={binding.cell_to_consumer} what="carrier share" />
            </div>
          </div>
        </div>
      ))}
    </section>
  );
}
