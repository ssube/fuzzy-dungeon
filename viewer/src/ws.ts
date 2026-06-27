import type { EvolutionFrame, Frame, HeatmapFrame, InitFrame, StateFrame, TrustFrame } from "./types";

export interface BridgeHandlers {
  onInit: (frame: InitFrame) => void;
  onState: (frame: StateFrame) => void;
  onStatus: (live: boolean) => void;
  onHeatmap?: (frame: HeatmapFrame) => void;
  onTrust?: (frame: TrustFrame) => void;
  onEvolution?: (frame: EvolutionFrame) => void;
}

/** Connects to the Python sim's websocket bridge and reconnects if it drops. */
export function connectBridge(url: string, handlers: BridgeHandlers): void {
  let socket: WebSocket | null = null;

  const open = () => {
    socket = new WebSocket(url);
    socket.onopen = () => handlers.onStatus(true);
    socket.onclose = () => {
      handlers.onStatus(false);
      setTimeout(open, 1000); // retry until the sim comes up
    };
    socket.onerror = () => socket?.close();
    socket.onmessage = (event) => {
      const frame = JSON.parse(event.data as string) as Frame;
      if (frame.type === "init") {
        handlers.onInit(frame);
      } else if (frame.type === "heatmap") {
        handlers.onHeatmap?.(frame);
      } else if (frame.type === "trust") {
        handlers.onTrust?.(frame);
      } else if (frame.type === "evolution") {
        handlers.onEvolution?.(frame);
      } else {
        handlers.onState(frame);
      }
    };
  };

  open();
}
