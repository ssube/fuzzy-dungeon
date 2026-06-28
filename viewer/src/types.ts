export type ShapeName = "cube" | "tube" | "sphere";
export type KindName = "hero" | "monster" | "treasure" | "door" | "other";

export interface EntityFrame {
  id: string;
  kind: KindName;
  shape?: ShapeName;
  x: number;
  y: number;
  team?: string;
  hp?: number;
  hp_max?: number;
  open?: boolean;
}

export interface DeathFrame {
  entity_id: string;
  team: string;
  x: number;
  y: number;
  tick: number;
}

export interface InitFrame {
  type: "init";
  width: number;
  height: number;
  tiles: string[];
}

export interface StateFrame {
  type: "state";
  tick: number;
  entities: EntityFrame[];
  deaths: DeathFrame[];
}

export interface HeatmapFrame {
  type: "heatmap";
  width: number;
  height: number;
  cells: number[]; // row-major intensity in [0, 1]
}

export interface TrustChannel {
  label: string;
  weight: number; // softmax weight in [0, 1]
}

export interface TrustFrame {
  type: "trust";
  goal: string;
  channels: TrustChannel[];
}

export interface EvolutionFitness {
  id: string;
  score: number;
  rank: number;
}

export interface EvolutionFrame {
  type: "evolution";
  generation: number;
  generations: number;
  phase: "generation-complete" | "showcase" | string;
  fitness: EvolutionFitness[];
  returns: Record<string, number>;
  best: EvolutionFitness | null;
  transfer: number;
}

export type Frame = InitFrame | StateFrame | HeatmapFrame | TrustFrame | EvolutionFrame;
