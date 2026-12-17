import { useCallback, useEffect, useState } from "react";

export const message = (err: unknown) => (err instanceof Error ? err.message : String(err));

/**
 * Load per key: null while loading, the value, or the error message. A value loaded for an
 * earlier key is never returned for a later one. `reload` fetches again for the same key.
 */
export function useLoad<T>(load: () => Promise<T>, key: string): [T | string | null, () => void] {
  const [loaded, setLoaded] = useState<{ key: string; round: number; value: T | string } | null>(null);
  const [round, setRound] = useState(0);
  useEffect(() => {
    let live = true;
    const set = (value: T | string) => live && setLoaded({ key, round, value });
    load().then(set, (e: unknown) => set(message(e)));
    return () => void (live = false);
    // `load` is a fresh closure each render; `key` names what it loads.
  }, [key, round]);
  const reload = useCallback(() => setRound((r) => r + 1), []);
  return [loaded?.key === key && loaded.round === round ? loaded.value : null, reload];
}
