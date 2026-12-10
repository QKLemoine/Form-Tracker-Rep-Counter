// The pose models, pinned: each is one exact file, checked against its SHA-256 before use, so the model
// can't change under the app (recorded fixtures and tuned constants such as maxAngularSpeed and the
// visibility thresholds belong to one model version). src/core/PoseEstimationModule.py reads the same
// table, poseModels.json.
//
// Full is vendored under web/public/models: it is the "latest" file Google serves, which differs from
// its only versioned one (float16/1), and it is what the fixtures were recorded with. Lite and heavy
// use their versioned float16/1 URLs, byte for byte the same as "latest".

import models from "./poseModels.json";

export type ModelVariant = "lite" | "full" | "heavy";

export interface PoseModel {
  /** An absolute URL, or a path under web/public for a vendored file. */
  url: string;
  sha256: string;
}

export const POSE_MODELS: Record<ModelVariant, PoseModel> = models;

/** Where to fetch `variant` from, with `baseUrl` the site's base (import.meta.env.BASE_URL). */
export function poseModelUrl(variant: ModelVariant, baseUrl: string): string {
  const { url } = POSE_MODELS[variant];
  return /^https?:\/\//.test(url) ? url : baseUrl + url;
}

/** The model as recorded in PoseTrack `source`: variant and the start of its hash, e.g. "mediapipe-pose-full@4eaa5eb7a983". */
export function poseSource(variant: ModelVariant): string {
  return `mediapipe-pose-${variant}@${POSE_MODELS[variant].sha256.slice(0, 12)}`;
}

export async function sha256Hex(bytes: BufferSource): Promise<string> {
  const digest = new Uint8Array(await crypto.subtle.digest("SHA-256", bytes));
  return Array.from(digest, (b) => b.toString(16).padStart(2, "0")).join("");
}

/** Throws unless `bytes` are exactly the pinned file for `variant`. */
export async function verifyPoseModel(variant: ModelVariant, bytes: BufferSource): Promise<void> {
  const hex = await sha256Hex(bytes);
  if (hex !== POSE_MODELS[variant].sha256) throw new Error(`pose model ${variant} has SHA-256 ${hex}, expected ${POSE_MODELS[variant].sha256}`);
}
