// When each camera frame was taken. The time a frame callback happens to run includes however
// long the main thread was busy with the last frame (pose inference, drawing, a re-plan), so it
// wobbles by several milliseconds from frame to frame, and every rep's timing inherits that.
// requestVideoFrameCallback says when the frame itself was captured: `captureTime` for a camera
// in browsers that report it, otherwise `mediaTime`, the frame's position in the stream.
//
// With capture times, a frame the page never got to (it was still busy) shows up as a gap of
// two or more frame intervals, which velocity.ts counts as dropped frames.

/** The parts of requestVideoFrameCallback's metadata used here. */
export type FrameTiming = Pick<VideoFrameCallbackMetadata, "mediaTime"> & { captureTime?: number };

export class FrameClock {
  /** Added to mediaTime (in ms) to put it on the performance.now() clock. */
  private mediaOffset: number | null = null;
  private last = -Infinity;

  /**
   * The frame's time in ms on the performance.now() clock: its capture time if known, else its
   * media time, else `now`. Never goes backwards, and moves on at least 1 ms per frame.
   */
  time(timing: FrameTiming | undefined, now: number): number {
    let t = now;
    if (timing && Number.isFinite(timing.captureTime)) {
      t = timing.captureTime!;
    } else if (timing && Number.isFinite(timing.mediaTime)) {
      const media = timing.mediaTime * 1000;
      // The stream started again from zero (a new camera): line its clock up with now again.
      if (this.mediaOffset === null || media + this.mediaOffset < this.last - 1000) this.mediaOffset = now - media;
      t = media + this.mediaOffset;
    }
    this.last = t > this.last ? t : this.last + 1;
    return this.last;
  }
}
