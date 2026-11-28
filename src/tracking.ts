// likeness settings for splat avatars, used by the live viewer and matching the tracking likeness-capture
// does when it builds a dataset, so the avatar is driven with the same expression semantics it was trained on.
//
// likeness's defaults exaggerate expressions (gain 1.2, mouth 2x, lip motion 1.8x) so stylised avatars
// read well; a photoreal avatar needs weights that match the face geometrically instead. On synthetic
// ground truth these halve the jaw error (0.20 -> 0.11 mean absolute) and sharpen the trained avatar.
import type { DriveOptions } from "likeness";

export const FAITHFUL_DRIVE: Partial<DriveOptions> = {
  gain: 1,
  mouthGain: 1,
  lipGain: 1,
  refine: true, // full-face landmark fit on top of MediaPipe's scores
};
