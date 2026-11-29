import { isRec, str } from './labelled';

/** Recorded metadata may be supplied by another author. Only feature pages are links. */
export function neuronpediaHref(value: unknown): string | null {
  const url = isRec(value) ? str(value.url) : null;
  if (!url) return null;
  return /^https:\/\/www\.neuronpedia\.org\/(?!\.{1,2}\/)[A-Za-z0-9_.-]+\/(?!\.{1,2}\/)[A-Za-z0-9_.-]+\/\d+$/.test(
    url,
  )
    ? url
    : null;
}

export function NeuronpediaLink({ value }: { value: unknown }) {
  const href = neuronpediaHref(value);
  if (!href) {
    const reason = isRec(value) ? str(value.reason) : null;
    return (
      <span className="faint">
        Neuronpedia unavailable: {reason ?? 'no valid feature link recorded'}
      </span>
    );
  }
  const origin = isRec(value) && isRec(value.origin) ? str(value.origin.kind) : null;
  return (
    <a
      href={href}
      target="_blank"
      rel="noopener noreferrer"
      title={`Supplied identity${origin ? ` (${origin})` : ''}; opens Neuronpedia`}
    >
      Neuronpedia ↗
    </a>
  );
}
