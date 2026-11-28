// The training dataset format: written by likeness-capture (export stage) for real footage and by
// synthetic.html for the synthetic reference set, read by trainer/likeness_splat/data.py.
// For real captures likeness-capture's export is the spec; it also writes eval/ (face regions of the
// held-out frames, scored by the trainer).
//
// data/<name>/frames.json + one RGBA PNG per frame (alpha = the head's mask).
// Cameras are pinhole, OpenCV convention (x right, y down, z forward), mapping ICT model space
// (metres, y up, face towards +z) to camera space: x_cam = R_wc x_model + t_wc.

export interface DatasetFrame {
  file: string;
  /** World (ICT model) to camera rotation, row-major 3x3. */
  R_wc: number[];
  t_wc: number[];
  fx: number;
  fy: number;
  cx: number;
  cy: number;
  /** ICT expression weights, in `expressionNames` order. */
  weights: number[];
  split: "train" | "test";
  /** Index of the source video frame (likeness-capture); lets held-out frames be checked against training. */
  source_index?: number;
}

export interface Dataset {
  version: 1;
  source: "synthetic" | "tracked";
  width: number;
  height: number;
  /** ICT expression names (IctModel.expressionNames). */
  expressionNames: string[];
  /** ICT identity coefficients the frames were captured with. */
  identity: number[];
  frames: DatasetFrame[];
}

/** Writes one file of a dataset through the dev server (vite.config.ts). */
export async function putFile(dataset: string, file: string, body: Blob | string): Promise<void> {
  const res = await fetch(`/api/dataset/${encodeURIComponent(dataset)}/${encodeURIComponent(file)}`, { method: "PUT", body });
  if (!res.ok) throw new Error(`saving ${file}: ${res.status} ${await res.text()}`);
}
