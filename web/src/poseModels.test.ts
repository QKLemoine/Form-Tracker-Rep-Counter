import { describe, expect, it } from "vitest";
import { POSE_MODELS, poseModelUrl, poseSource, sha256Hex, verifyPoseModel, type ModelVariant } from "./poseModels";

const VARIANTS: ModelVariant[] = ["lite", "full", "heavy"];

describe("pinned pose models", () => {
  it("never fetches a moving 'latest' model", () => {
    for (const variant of VARIANTS) {
      const url = poseModelUrl(variant, "/");
      expect(url).not.toMatch(/latest/);
      expect(url).toMatch(new RegExp(`pose_landmarker_${variant}\\.task$`));
      expect(POSE_MODELS[variant].sha256).toMatch(/^[0-9a-f]{64}$/);
    }
  });

  it("serves the vendored model from the site's base", () => {
    expect(poseModelUrl("full", "/HandTrackingProj/")).toBe("/HandTrackingProj/models/pose_landmarker_full.task");
  });

  // tests/test_pose_estimation.py checks the vendored file against this table.
  it("hashes the way the table records hashes", async () => {
    expect(await sha256Hex(new TextEncoder().encode("abc"))).toBe("ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
  });

  it("refuses a model that isn't the pinned file", async () => {
    await expect(verifyPoseModel("full", new TextEncoder().encode("not the model"))).rejects.toThrow(/SHA-256/);
  });

  it("records the model's hash in PoseTrack source", () => {
    expect(poseSource("full")).toBe(`mediapipe-pose-full@${POSE_MODELS.full.sha256.slice(0, 12)}`);
    expect(new Set(VARIANTS.map(poseSource)).size).toBe(3);
  });
});
