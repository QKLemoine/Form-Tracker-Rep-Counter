import { FilesetResolver, PoseLandmarker, type Landmark, type NormalizedLandmark } from "@mediapipe/tasks-vision";
import { poseModelUrl, poseSource, verifyPoseModel, type ModelVariant } from "./poseModels";

export type { ModelVariant } from "./poseModels";

/** The pinned model file for `variant`, refused unless its hash matches. */
async function loadModel(variant: ModelVariant): Promise<Uint8Array> {
  const url = poseModelUrl(variant, import.meta.env.BASE_URL);
  const response = await fetch(url);
  if (!response.ok) throw new Error(`could not fetch pose model from ${url}: HTTP ${response.status}`);
  const bytes = await response.arrayBuffer();
  await verifyPoseModel(variant, bytes);
  return new Uint8Array(bytes);
}

export interface Pose {
  /** Position in the image, normalized to 0-1 per axis, with a visibility score. */
  image: NormalizedLandmark[];
  /** Estimated 3D position in metres, relative to the hips. */
  world: Landmark[];
}

export class PoseDetector {
  private lastTimestampMs = -1;

  private constructor(
    private readonly landmarker: PoseLandmarker,
    readonly delegate: "GPU" | "CPU",
    /** The model, as recorded in PoseTrack `source`, hash included. */
    readonly source: string,
  ) {}

  static async create(variant: ModelVariant = "full"): Promise<PoseDetector> {
    const [fileset, model] = await Promise.all([FilesetResolver.forVisionTasks(`${import.meta.env.BASE_URL}mediapipe-wasm`), loadModel(variant)]);
    const source = poseSource(variant);
    const create = (delegate: "GPU" | "CPU") =>
      PoseLandmarker.createFromOptions(fileset, {
        baseOptions: { modelAssetBuffer: model, delegate },
        runningMode: "VIDEO",
        numPoses: 1,
      });
    try {
      return new PoseDetector(await create("GPU"), "GPU", source);
    } catch {
      // Some phones and browsers can't run WebGL inference; the CPU path is slower but works.
      return new PoseDetector(await create("CPU"), "CPU", source);
    }
  }

  /** The most prominent pose in the frame, or null if no one is in view. */
  detect(frame: HTMLVideoElement, timestampMs: number): Pose | null {
    // VIDEO mode rejects timestamps that don't strictly increase.
    const ts = Math.max(Math.round(timestampMs), this.lastTimestampMs + 1);
    this.lastTimestampMs = ts;
    const result = this.landmarker.detectForVideo(frame, ts);
    const image = result.landmarks[0];
    const world = result.worldLandmarks[0];
    return image && world ? { image, world } : null;
  }

  close(): void {
    this.landmarker.close();
  }
}
