/**
 * The molecular viewport.
 *
 * The renderer is the same one the CLI opens, loaded in embedded mode: the
 * canvas, the element legend and the hover tooltip, with the standalone page's
 * header, tabs, panels and status switched off. One renderer, two shells.
 *
 * Everything crosses a versioned contract. This component never reaches into
 * the frame's document, and the renderer never fetches a path — the shell owns
 * the filesystem.
 */

import { useEffect, useRef } from "react";

import type { OrbitClient, OrbitEvent } from "../lib/orbit";

interface Props {
  client: OrbitClient;
  scene: unknown;
  hasGeometry: boolean;
  onEvent: (event: OrbitEvent) => void;
  placeholder?: React.ReactNode;
}

export function Orbit({
  client,
  scene,
  hasGeometry,
  onEvent,
  placeholder,
}: Props) {
  const frame = useRef<HTMLIFrameElement>(null);

  useEffect(() => {
    client.attach(frame.current);
    const handler = (message: MessageEvent) => {
      const event = client.receive(message);
      if (event) onEvent(event);
    };
    window.addEventListener("message", handler);
    return () => {
      window.removeEventListener("message", handler);
      client.attach(null);
    };
  }, [client, onEvent]);

  useEffect(() => {
    if (scene) client.send("load_scene", { scene });
  }, [client, scene]);

  return (
    <div className="orbit">
      <iframe
        ref={frame}
        src="/orbit.html?embedded=1"
        title="Molecular viewport"
        className="orbit-frame"
      />
      {!scene && !hasGeometry && (
        <div className="orbit-empty">{placeholder}</div>
      )}
    </div>
  );
}
